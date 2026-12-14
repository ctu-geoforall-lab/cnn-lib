# cnn-lib

CNN tools and scripts allowing the user to choose a CNN architecture and train
it/use it for semantic segmentation.

The tools started as source code accompanying
[this PhD project](https://github.com/ctu-geoforall-lab-projects/phd-pesek-2024/tree/master).
By the time and meanwhile, the code started to be used also for other projects
at CTU GeoForAll Lab. In order to keep the code frozen at the moment of
the defense of the thesis, any further development since Nov 2024 happens here.

Starting from 2025, the tools are provided as a pip package in order to make it
easier for other projects to override its classes without code duplication.

## Dataset structure

The dataset is expected to be provided in the following structure:

```
path/to/my/dataset/
├── label_colors.txt
├── im1_image.tif
├── im1_label.tif
├── im2_image.tif
├── im2_label.tif
└── ...
```

`label_colors.txt` contains mappings of classes that can be found in the
`*label.tif` files to the colours we plan to visualize them with. The filename
is strict. An example of how such file could look like for a dataset with three
classes:

```
1,1
2,2
3,64
```

During the training or detection step, four extra folders are going to be
created; they will serve as data sources for the operation. They will contain
patches of a specified size (see parameters of the scripts below) created from
the original images. In the case these directories already exist when running a
script, no data preparation will be done (it is recommended to use the
`--force_dataset_generation` in such case if the source dataset has been
modified).

An example of the dataset structure after the creation of the intermediate
directories.

```
path/to/my/dataset/
├── label_colors.txt
├── im1_image.tif
├── im1_label.tif
├── im2_image.tif
├── im2_label.tif
├── train_images
│   ├── image_0.tif
│   ├── image_1.tif
│   ├── image_2.tif
│   └── image_4.tif
├── train_masks
│   ├── image_0.tif
│   ├── image_1.tif
│   ├── image_2.tif
│   └── image_4.tif
├── val_images
│   └── image_3.tif
└── val_masks
    └── image_3.tif
```

## Training

To train your model, use one of the followings based on the preferred approach:

1. A script approach: `bin/train.py`
2. A function approach: `from cnn_lib import train; train.run() `

Both of the approaches share the same arguments. See the `--help` of the script
below:

```
usage: train.py [-h] [--operation {train,fine-tune}] --data_dir DATA_DIR
                [--input_regex INPUT_REGEX]
                --output_dir OUTPUT_DIR [--model {U-Net,SegNet,DeepLab,FCN}]
                [--model_fn MODEL_FN] [--weights_path WEIGHTS_PATH]
                [--visualization_path VISUALIZATION_PATH]
                [--nr_epochs NR_EPOCHS] [--initial_epoch INITIAL_EPOCH]
                [--batch_size BATCH_SIZE]
                [--loss_function {binary_crossentropy,categorical_crossentropy,dice,focal,tversky}]
                [--seed SEED] [--patience PATIENCE]
                [--tensor_height TENSOR_HEIGHT] [--tensor_width TENSOR_WIDTH]
                [--monitored_value MONITORED_VALUE]
                [--force_dataset_generation FORCE_DATASET_GENERATION]
                [--fit_dataset_in_memory FIT_DATASET_IN_MEMORY]
                [--augment_training_dataset AUGMENT_TRAINING_DATASET]
                [--tversky_alpha TVERSKY_ALPHA] [--tversky_beta TVERSKY_BETA]
                [--focal_gamma FOCAL_GAMMA]
                [--dropout_rate_input DROPOUT_RATE_INPUT]
                [--dropout_rate_hidden DROPOUT_RATE_HIDDEN]
                [--validation_set_percentage VALIDATION_SET_PERCENTAGE]
                [--filter_by_classes FILTER_BY_CLASSES]
                [--padding_mode {reflect,symmetric,edge,constant}] 
                [--mask_ignore_value MASK_IGNORE_VALUE]
                [--backbone {ResNet50,ResNet101,ResNet152,VGG16}]
                [--frozen_layer_groups FROZEN_LAYER_GROUPS]
                [--skip_mismatch SKIP_MISMATCH]

Run training or fine-tuning

optional arguments:
  -h, --help            show this help message and exit
  --operation {train,fine-tune}
                        Choose either to train the model or to use a trained
                        one for detection
  --data_dir DATA_DIR   Path to the directory containing images and labels
  --input_regex INPUT_REGEX
                        Regex to be used to filter data supposed to be used for
                        training.The images still have to have "image" in their
                        names while labelshave to have "label" in their names.
  --output_dir OUTPUT_DIR
                        Path where logs and the model will be saved
  --model {U-Net,SegNet,DeepLab,FCN}
                        Model architecture
  --model_fn MODEL_FN   Output model filename
  --weights_path WEIGHTS_PATH
                        ONLY FOR OPERATION == FINE-TUNE: Input weights path
  --visualization_path VISUALIZATION_PATH
                        Path to a directory where the accuracy visualization
                        will be saved
  --nr_epochs NR_EPOCHS
                        Number of epochs to train the model. Note that in
                        conjunction with initial_epoch, epochs is to be
                        understood as the final epoch
  --initial_epoch INITIAL_EPOCH
                        ONLY FOR OPERATION == FINE-TUNE: Epoch at which to
                        start training (useful for resuming a previous
                        training run)
  --batch_size BATCH_SIZE
                        The number of samples that will be propagated through
                        the network at once
  --loss_function {binary_crossentropy,categorical_crossentropy,dice,focal,tversky}
                        A function that maps the training onto a real number
                        representing cost associated with the epoch
  --seed SEED           Generator random seed
  --patience PATIENCE   Number of epochs with no improvement after which
                        training will be stopped
  --tensor_height TENSOR_HEIGHT
                        Height of the tensor representing the image
  --tensor_width TENSOR_WIDTH
                        Width of the tensor representing the image
  --monitored_value MONITORED_VALUE
                        Metric name to be monitored
  --force_dataset_generation FORCE_DATASET_GENERATION
                        Boolean to force the dataset structure generation
  --fit_dataset_in_memory FIT_DATASET_IN_MEMORY
                        Boolean to load the entire dataset into memory instead
                        of opening new files with each request - results in
                        the reduction of I/O operations and time, but could
                        result in huge memory needs in case of a big dataset
  --augment_training_dataset AUGMENT_TRAINING_DATASET
                        Boolean to augment the training dataset with
                        rotations, shear and flips
  --tversky_alpha TVERSKY_ALPHA
                        ONLY FOR LOSS_FUNCTION == TVERSKY: Coefficient alpha
  --tversky_beta TVERSKY_BETA
                        ONLY FOR LOSS_FUNCTION == TVERSKY: Coefficient beta
  --focal_gamma FOCAL_GAMMA
                        ONLY FOR LOSS_FUNCTION == FOCAL: Focusing parameter
                        gamma
  --dropout_rate_input DROPOUT_RATE_INPUT
                        Fraction of the input units of the input layer to drop
  --dropout_rate_hidden DROPOUT_RATE_HIDDEN
                        Fraction of the input units of the hidden layers to
                        drop
  --validation_set_percentage VALIDATION_SET_PERCENTAGE
                        If generating the dataset - Percentage of the entire
                        dataset to be used for the validation or detection in
                        the form of a decimal number
  --filter_by_classes FILTER_BY_CLASSES
                        If generating the dataset - Classes of interest. If
                        specified, only samples containing at least one of
                        them will be created. If filtering by multiple
                        classes, specify their values comma-separated (e.g.
                        "1,2,6" to filter by classes 1, 2 and 6)
  --padding_mode {reflect,symmetric,edge,constant}
                        Padding mode for edge tiles when the image dimensions
                        are not divisible by tensor_shape. If None (default),
                        a shift window approach is used instead, where edge
                        tiles overlap with their neighbors to avoid partial
                        tiles.
  --mask_ignore_value MASK_IGNORE_VALUE
                        Label value assigned to padded regions in mask tiles
                        (default: 255). Only relevant when padding_mode is
                        set. Must not overlap with any valid class label
                        defined in label_colors.txt, as the loss function
                        relies on unrecognized pixel values producing all-zero
                        one-hot encodings to exclude padded pixels from loss
                        computation.
  --backbone {ResNet50,ResNet101,ResNet152,VGG16}
                        Backbone architecture
  --frozen_layer_groups FROZEN_LAYER_GROUPS
                        ONLY FOR OPERATION == FINE-TUNE: Comma-separated list
                        of layer-name patterns to freeze after loading donor
                        weights. Substring matching is used, so
                        "downsampling_block0" freezes all layers whose name
                        contains that string. Pass "all" to freeze the entire
                        backbone and train only the classifier head.
                        E.g. "downsampling_block0,downsampling_block1"
  --skip_mismatch SKIP_MISMATCH
                        ONLY FOR OPERATION == FINE-TUNE: Skip layers whose
                        weight shapes differ from the donor checkpoint
                        (default True). Useful when the number of bands or
                        classes changed between the donor and target datasets.
```

## Detection

Once you have a trained model, you can run the detection using one of the
followings based on the preferred approach:

1. A script approach: `bin/detect.py`
2. A function approach: `from cnn_lib import detect; detect.run() `

Both of the approaches share the same arguments. See the `--help` of the script
below:

```
usage: detect.py [-h] --data_dir DATA_DIR [--model {U-Net,SegNet,DeepLab,FCN}]
                 [--input_regex INPUT_REGEX] [--weights_path WEIGHTS_PATH]
                 [--visualization_path VISUALIZATION_PATH]
                 [--batch_size BATCH_SIZE] [--seed SEED]
                 [--tensor_height TENSOR_HEIGHT] [--tensor_width TENSOR_WIDTH]
                 [--force_dataset_generation FORCE_DATASET_GENERATION]
                 [--fit_dataset_in_memory FIT_DATASET_IN_MEMORY]
                 [--validation_set_percentage VALIDATION_SET_PERCENTAGE]
                 [--filter_by_classes FILTER_BY_CLASSES]
                 [--padding_mode {reflect,symmetric,edge,constant}] 
                 [--mask_ignore_value MASK_IGNORE_VALUE]
                 [--backbone {ResNet50,ResNet101,ResNet152,VGG16}]
                 [--ignore_masks IGNORE_MASKS]

Run detection

optional arguments:
  -h, --help            show this help message and exit
  --data_dir DATA_DIR   Path to the directory containing images and labels
  --input_regex INPUT_REGEX
                        Regex to be used to filter data supposed to be used for
                        training.The images still have to have "image" in their
                        names while labelshave to have "label" in their names.
  --model {U-Net,SegNet,DeepLab,FCN}
                        Model architecture
  --weights_path WEIGHTS_PATH
                        Input weights path
  --visualization_path VISUALIZATION_PATH
                        Path to a directory where the detection visualizations
                        will be saved
  --batch_size BATCH_SIZE
                        The number of samples that will be propagated through
                        the network at once
  --seed SEED           Generator random seed
  --tensor_height TENSOR_HEIGHT
                        Height of the tensor representing the image
  --tensor_width TENSOR_WIDTH
                        Width of the tensor representing the image
  --force_dataset_generation FORCE_DATASET_GENERATION
                        Boolean to force the dataset structure generation
  --fit_dataset_in_memory FIT_DATASET_IN_MEMORY
                        Boolean to load the entire dataset into memory instead
                        of opening new files with each request - results in
                        the reduction of I/O operations and time, but could
                        result in huge memory needs in case of a big dataset
  --validation_set_percentage VALIDATION_SET_PERCENTAGE
                        If generating the dataset - Percentage of the entire
                        dataset to be used for the detection in the form of
                        a decimal number
  --filter_by_classes FILTER_BY_CLASSES
                        If generating the dataset - Classes of interest. If
                        specified, only samples containing at least one of
                        them will be created. If filtering by multiple
                        classes, specify their values comma-separated (e.g.
                        "1,2,6" to filter by classes 1, 2 and 6)
  --padding_mode {reflect,symmetric,edge,constant}
                        Padding mode for edge tiles when the image dimensions
                        are not divisible by tensor_shape. If None (default),
                        a shift window approach is used instead, where edge
                        tiles overlap with their neighbors to avoid partial
                        tiles.
  --mask_ignore_value MASK_IGNORE_VALUE
                        Label value assigned to padded regions in mask tiles
                        (default: 255). Only relevant when padding_mode is
                        set. Must not overlap with any valid class label
                        defined in label_colors.txt, as the loss function
                        relies on unrecognized pixel values producing all-zero
                        one-hot encodings to exclude padded pixels from loss
                        computation.
  --backbone {ResNet50,ResNet101,ResNet152,VGG16}
                        Backbone architecture
  --ignore_masks IGNORE_MASKS
                        Boolean to decide if computing also average statistics
                        based on ground truth data or running only
                        the prediction
```

## Warnings, Fun-Facts, Hungry Freaks, and Letyouknows

1. Training SegNet on CPUs and GPUs produce different models. Unfortunately,
   the function that is used on CPUs to make everything faster --
   `tf.nn.max_pool_with_argmax` -- does not work for backpropagation on GPUs.
   This means two things:
   1. It is actually usually faster to run SegNet training on CPUs than on
      GPUs unless you have only a very little number of CPUs
   2. The manual implementation of the function's alternative has a
      different gradient than the official TensorFlow function. Therefore,
      the updates are different and seeded trainings produce different
      models for CPU and GPU. However, models produced on CPUs are
      consistent with other CPU-based models, and the same applies to GPUs.
   3. Detection can be run on GPU even with a model that was trained on CPUs
      -- there is no backpropagation during the detection and there are no
      trainable parameters in the layer. Then it usually runs faster on GPUs.
