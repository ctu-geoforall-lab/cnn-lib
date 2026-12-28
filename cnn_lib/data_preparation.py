#!/usr/bin/python3

import os
import glob
import shutil


import numpy as np

from osgeo import gdal

from cnn_lib.cnn_exceptions import DatasetError


def generate_dataset_structure(
    data_dir: str,
    input_regex: str,
    tensor_shape: tuple[int, int] = (256, 256),
    val_set_pct: float = 0.2,
    filter_by_class: str | None = None,
    augment: bool = True,
    ignore_masks: bool = False,
    padding_mode: str | None = None,
    mask_ignore_value: int = 255,
    verbose: int = 1,
) -> None:
    """Generate the expected dataset structure.

    Will generate directories train_images, train_masks, val_images and
    val_masks.

    :param data_dir: path to the directory containing images
    :param input_regex: regex to be used to filter data supposed to be used
        for training
    :param tensor_shape: shape of the first two dimensions of input tensors
    :param val_set_pct: percentage of the validation images in the dataset
    :param filter_by_class: classes of interest (if specified, only samples
        containing at least one of them will be created)
    :param augment: boolean saying whether to augment the dataset or not
    :param ignore_masks: do not create masks
    :param padding_mode: padding mode for edge tiles ('reflect', 'symmetric',
        'edge', 'constant', or None for no padding - shift window behavior)
    :param mask_ignore_value: label value for padded mask regions (default 255)
    :param verbose: verbosity (0=quiet, >0 verbose)
    """
    # Create folders to hold images and masks
    if ignore_masks is False:
        dirs = ('train_images', 'train_masks', 'val_images', 'val_masks')
    else:
        dirs = ('train_images', 'val_images')

    for directory in dirs:
        dir_full_path = os.path.join(data_dir, directory)
        if os.path.isdir(dir_full_path):
            shutil.rmtree(dir_full_path)

        os.makedirs(dir_full_path)

    dir_names = train_val_determination(val_set_pct)

    # tile and write samples
    filtered_files = sorted(
        glob.glob(os.path.join(data_dir, f'*{input_regex}*'))
    )
    source_images = [i for i in filtered_files if 'image' in i]
    for i in source_images:
        tile(
            i,
            i.replace('image', 'label'),
            tensor_shape,
            filter_by_class,
            augment,
            dir_names,
            ignore_masks,
            padding_mode,
            mask_ignore_value,
        )

    # check if there are some training data
    train_images_nr = len(os.listdir(os.path.join(data_dir, 'train_images')))
    val_images_nr = len(os.listdir(os.path.join(data_dir, 'val_images')))
    if train_images_nr + val_images_nr == 0:
        raise DatasetError(
            'No training samples created. Check the size of '
            'the images in the data_dir or the appearance of '
            'the classes you are interested in in labels'
        )
    elif verbose > 0:
        print(
            'Created {} training and {} validation samples from {} '
            'provided image(s).'.format(
                train_images_nr, val_images_nr, len(source_images)
            )
        )


def tile(
    scene_path: str,
    labels_path: str,
    tensor_shape: tuple[int, int],
    filter_by_class: str | None = None,
    augment: bool = True,
    dir_names=None,
    ignore_masks: bool = False,
    padding_mode: str | None = None,
    mask_ignore_value: int = 255,
) -> None:
    """Tile the big scene into smaller samples and write them.

    If filter_by_class is not None, only samples containing at least one of
    these classes of interest will be returned.
    If augment is True, data are augmented by every sample being rotated by
    90, 180, and 270 degrees.

    :param scene_path: path to the image to be cut
    :param labels_path: path to the image with labels to be cut
    :param tensor_shape: shape of the first two dimensions of input tensors
    :param filter_by_class: classes of interest (if specified, only samples
        containing at least one of them will be returned)
    :param augment: boolean saying whether to augment the dataset or not
    :param dir_names: a generator determining directory names (train/val)
    :param ignore_masks: do not create masks
    :param padding_mode: padding mode for edge tiles ('reflect', 'symmetric',
        'edge', 'constant', or None for no padding - shift window behavior)
    :param mask_ignore_value: label value for padded mask regions (default 255)
    """
    rows_step = tensor_shape[0]
    cols_step = tensor_shape[1]

    # do we filter by classes?
    if filter_by_class is not None:
        filter_by_class = [int(i) for i in filter_by_class.split(',')]

    driver = gdal.GetDriverByName('GTiff')

    # single open for all scene metadata
    scene_src = gdal.Open(scene_path, gdal.GA_ReadOnly)
    nr_bands = scene_src.RasterCount
    projection = scene_src.GetProjection()
    data_type = scene_src.GetRasterBand(1).DataType
    nr_rows = scene_src.RasterYSize
    nr_cols = scene_src.RasterXSize
    raw_geo = scene_src.GetGeoTransform()

    if cols_step == rows_step:
        rotations = (0, 1, 2, 3) if augment else (0,)
    else:
        rotations = (0, 2) if augment else (0,)

    # do not write aux.xml files
    os.environ['GDAL_PAM_ENABLED'] = 'NO'

    # get variables for the loop checks
    if ignore_masks is False:
        labels = gdal.Open(labels_path, gdal.GA_ReadOnly)
        labels_np = labels.GetRasterBand(1).ReadAsArray()
        labels = None
    else:
        labels_np = None

    scene_dir, scene_name = os.path.split(scene_path[:-10])

    geo_transform = list(raw_geo)

    for i in range(0, nr_cols, cols_step):
        i, actual_cols, right_pad = _resolve_tile_edge(
            i, cols_step, nr_cols, padding_mode
        )

        for j in range(0, nr_rows, rows_step):
            j, actual_rows, bottom_pad = _resolve_tile_edge(
                j, rows_step, nr_rows, padding_mode
            )

            # if filtering, check if it makes sense to continue
            if filter_by_class is not None and ignore_masks is False:
                labels_cropped = labels_np[
                    j : j + actual_rows, i : i + actual_cols
                ]
                if not np.isin(labels_cropped, filter_by_class).any():
                    # no occurrence of classes to filter by - continue with
                    # next patch
                    continue

            # CROPPING SECTION

            # read all bands at once as a (bands, rows, cols) array
            scene_array = scene_src.ReadAsArray(i, j, actual_cols, actual_rows)
            if right_pad > 0 or bottom_pad > 0:
                scene_array = np.pad(
                    scene_array,
                    ((0, 0), (0, bottom_pad), (0, right_pad)),
                    mode=padding_mode,
                )

            geo_transform[0] = raw_geo[0] + i * raw_geo[1]
            geo_transform[3] = raw_geo[3] + j * raw_geo[5]

            if ignore_masks is False:
                mask_array = labels_np[j : j + actual_rows, i : i + actual_cols]
                if right_pad > 0 or bottom_pad > 0:
                    mask_array = np.pad(
                        mask_array,
                        ((0, bottom_pad), (0, right_pad)),
                        mode='constant',
                        constant_values=mask_ignore_value,
                    )
            else:
                mask_array = None

            dir_name = next(dir_names)
            active_rotations = rotations if dir_name == 'train' else (0,)

            for rot_k in active_rotations:
                suffix = f'_rot{rot_k * 90}' if rot_k > 0 else ''

                out_scene_path = os.path.join(
                    scene_dir,
                    '{}_images'.format(dir_name),
                    scene_name + f'_{i}_{j}{suffix}.tif',
                )
                out_scene = driver.Create(
                    out_scene_path, cols_step, rows_step, nr_bands, data_type
                )
                out_scene.SetGeoTransform(geo_transform)
                out_scene.SetProjection(projection)
                for band_i in range(nr_bands):
                    out_scene.GetRasterBand(band_i + 1).WriteArray(
                        np.rot90(scene_array[band_i], rot_k)
                    )
                out_scene = None

                if ignore_masks is False:
                    out_mask_path = os.path.join(
                        scene_dir,
                        '{}_masks'.format(dir_name),
                        scene_name + f'_{i}_{j}{suffix}.tif',
                    )
                    out_mask = driver.Create(
                        out_mask_path, cols_step, rows_step, 1, gdal.GDT_UInt16
                    )
                    out_mask.SetGeoTransform(geo_transform)
                    out_mask.SetProjection(projection)
                    out_mask.GetRasterBand(1).WriteArray(
                        np.rot90(mask_array, rot_k)
                    )
                    out_mask = None
    scene_src = None


def _resolve_tile_edge(
    pos: int, step: int, max_size: int, padding_mode: str | None
) -> tuple[int, int, int]:
    if padding_mode is None:
        if pos + step > max_size:
            pos = max_size - step
        return pos, step, 0
    else:
        actual = min(step, max_size - pos)
        pad = step - actual
        return pos, actual, pad


def train_val_determination(pct: float):
    """Return the decision if the sample will be part of the train or val set.

    :param pct: Percentage at which a val determinator is returned
    """
    cur_pct = 0
    while True:
        cur_pct += pct
        if cur_pct < 1:
            yield 'train'
        else:
            cur_pct -= 1
            yield 'val'
