"""Compare training outputs with the reference outputs recorded on this CPU."""

import os
import sys
import filecmp
import shutil

from difflib import unified_diff

import pytest

import cnn_lib.train as train


def stored_fn(identifier: str, reference_dir: str | os.PathLike[str]) -> str:
    """Path of the reference output valid for this machine.

    :param identifier: identifier of the training setting
    :param reference_dir: directory with this CPU's reference outputs
    :return: path to the stored output file
    """
    return os.path.join(reference_dir, f'{identifier}.txt')


def report_file(identifier: str, reference_dir: str | os.PathLike[str]) -> str:
    """Report the inconsistency of two files.

    To be called when output comparison assert fails.

    :param identifier: identifier of the training setting
    :param reference_dir: directory with this CPU's reference outputs
    :return: string message reporting the content of the new output
    """
    sys.stdout.write(
        f'Output for setting {identifier} not consistent with '
        'the stored results. The diff is as follows:\n\n'
    )

    with open(f'/tmp/{identifier}.txt') as left:
        with open(stored_fn(identifier, reference_dir)) as right:
            sys.stdout.writelines(
                unified_diff(left.readlines(), right.readlines())
            )

    return f'Inconsistency in outputs of setting {identifier}'


class TestCmd:
    def test_001a_plain_architectures(
        self, capsys: pytest.CaptureFixture[str], reference_dir: os.PathLike
    ) -> None:
        """Test the consistency of a small cloud classification sample.

        Test U-Net and SegNet, with and without dropout.

        :param capsys: a builtin pytest fixture that ispassed into any
                       test to capture stdin/stdout
        :param reference_dir: directory with this CPU's reference outputs
        """
        training_data_dir = os.path.join(
            '/tmp', 'training_data', 'training_set_clouds_multiclass'
        )

        # tests for architectures without backbone models
        for architecture in ('U-Net', 'SegNet'):
            for dropout in (0, 0.5):
                identifier = f'{architecture.lower()}_drop{dropout}_categorical_crossentropy'
                output_dir = f'/tmp/output_{identifier}'

                train.run(
                    operation='train',
                    model=architecture,
                    data_dir=training_data_dir,
                    output_dir=output_dir,
                    model_fn=f'{output_dir}/model.weights.h5',
                    visualization_path=output_dir,
                    nr_epochs=2,
                    dropout_rate_hidden=dropout,
                    val_set_pct=0.5,
                    monitored_value='val_loss',
                    loss_function='categorical_crossentropy',
                    tensor_shape=(256, 256),
                    filter_by_class='1,2',
                    seed=1,
                    name=identifier,
                    verbose=0,
                    summary_line_length=76,
                )

                cap = capsys.readouterr()

                with open(f'/tmp/{identifier}.txt', 'w') as out:
                    out.write(cap.out)

                assert filecmp.cmp(
                    f'/tmp/{identifier}.txt',
                    stored_fn(identifier, reference_dir),
                ), report_file(identifier, reference_dir)

                shutil.rmtree(output_dir)

    def test_001b_deeplab_backbones(
        self, capsys: pytest.CaptureFixture[str], reference_dir: os.PathLike
    ) -> None:
        """Test the consistency of a small cloud classification sample.

        Test DeepLab over its ResNet backbones, with and without dropout.

        :param capsys: a builtin pytest fixture that ispassed into any
                       test to capture stdin/stdout
        :param reference_dir: directory with this CPU's reference outputs
        """
        training_data_dir = os.path.join(
            '/tmp', 'training_data', 'training_set_clouds_multiclass'
        )

        # tests for architectures with backbone models
        architecture = 'DeepLab'
        for backbone in ('ResNet50', 'ResNet101', 'ResNet152'):
            for dropout in (0, 0.5):
                identifier = f'{architecture.lower()}_drop{dropout}_{backbone}_categorical_crossentropy'
                output_dir = f'/tmp/output_{identifier}'

                train.run(
                    operation='train',
                    model=architecture,
                    data_dir=training_data_dir,
                    output_dir=output_dir,
                    model_fn=f'{output_dir}/model.weights.h5',
                    visualization_path=output_dir,
                    nr_epochs=2,
                    dropout_rate_hidden=dropout,
                    val_set_pct=0.5,
                    monitored_value='val_loss',
                    loss_function='categorical_crossentropy',
                    tensor_shape=(256, 256),
                    filter_by_class='1,2',
                    seed=1,
                    backbone=backbone,
                    name=identifier,
                    verbose=0,
                    summary_line_length=76,
                )

                cap = capsys.readouterr()

                with open(f'/tmp/{identifier}.txt', 'w') as out:
                    out.write(cap.out)

                assert filecmp.cmp(
                    f'/tmp/{identifier}.txt',
                    stored_fn(identifier, reference_dir),
                ), report_file(identifier, reference_dir)

                shutil.rmtree(output_dir)

    def test_001c_fcn_backbone(
        self, capsys: pytest.CaptureFixture[str], reference_dir: os.PathLike
    ) -> None:
        """Test the consistency of a small cloud classification sample.

        Test FCN/VGG16, with and without dropout.

        :param capsys: a builtin pytest fixture that ispassed into any
                       test to capture stdin/stdout
        :param reference_dir: directory with this CPU's reference outputs
        """
        training_data_dir = os.path.join(
            '/tmp', 'training_data', 'training_set_clouds_multiclass'
        )

        architecture = 'FCN'
        for backbone in ('VGG16',):
            for dropout in (0, 0.5):
                identifier = f'{architecture.lower()}_drop{dropout}_{backbone}_categorical_crossentropy'
                output_dir = f'/tmp/output_{identifier}'

                train.run(
                    operation='train',
                    model=architecture,
                    data_dir=training_data_dir,
                    output_dir=output_dir,
                    model_fn=f'{output_dir}/model.weights.h5',
                    visualization_path=output_dir,
                    nr_epochs=2,
                    dropout_rate_hidden=dropout,
                    val_set_pct=0.5,
                    monitored_value='val_loss',
                    loss_function='categorical_crossentropy',
                    tensor_shape=(192, 192),
                    filter_by_class='1,2',
                    seed=1,
                    backbone=backbone,
                    name=identifier,
                    verbose=0,
                    summary_line_length=76,
                )

                cap = capsys.readouterr()

                with open(f'/tmp/{identifier}.txt', 'w') as out:
                    out.write(cap.out)

                assert filecmp.cmp(
                    f'/tmp/{identifier}.txt',
                    stored_fn(identifier, reference_dir),
                ), report_file(identifier, reference_dir)

                shutil.rmtree(output_dir)

    def test_002_loss(
        self, capsys: pytest.CaptureFixture[str], reference_dir: os.PathLike
    ) -> None:
        """Test the consistency of a small cloud classification sample.

        Test the consistency of loss functions.

        :param capsys: a builtin pytest fixture that ispassed into any test to
                       capture stdin/stdout
        :param reference_dir: directory with this CPU's reference outputs
        """
        training_data_dir = os.path.join(
            '/tmp', 'training_data', 'training_set_clouds_multiclass'
        )
        # TODO: Add binary loss

        for loss in ('categorical_crossentropy', 'dice'):
            identifier = f'u-net_drop0_{loss}'
            output_dir = f'/tmp/output_{identifier}'

            train.run(
                operation='train',
                model='U-Net',
                data_dir=training_data_dir,
                output_dir=output_dir,
                model_fn=f'{output_dir}/model.weights.h5',
                visualization_path=output_dir,
                nr_epochs=2,
                dropout_rate_hidden=0,
                val_set_pct=0.5,
                monitored_value='val_loss',
                loss_function=loss,
                tensor_shape=(256, 256),
                filter_by_class='1,2',
                seed=1,
                name=identifier,
                verbose=0,
                summary_line_length=76,
            )

            cap = capsys.readouterr()

            with open(f'/tmp/{identifier}.txt', 'w') as out:
                out.write(cap.out)

            assert filecmp.cmp(
                f'/tmp/{identifier}.txt',
                stored_fn(identifier, reference_dir),
            ), report_file(identifier, reference_dir)

            shutil.rmtree(output_dir)

        # test tversky
        for alpha, beta in ((0.3, 0.7), (0.7, 0.3)):
            identifier = f'u-net_drop0_tversky_{alpha}_{beta}'
            output_dir = f'/tmp/output_{identifier}'

            train.run(
                operation='train',
                model='U-Net',
                data_dir=training_data_dir,
                output_dir=output_dir,
                model_fn=f'{output_dir}/model.weights.h5',
                visualization_path=output_dir,
                nr_epochs=2,
                dropout_rate_hidden=0,
                val_set_pct=0.5,
                monitored_value='val_loss',
                loss_function='tversky',
                tensor_shape=(256, 256),
                filter_by_class='1,2',
                seed=1,
                tversky_alpha=alpha,
                tversky_beta=beta,
                name=identifier,
                verbose=0,
                summary_line_length=76,
            )

            cap = capsys.readouterr()

            with open(f'/tmp/{identifier}.txt', 'w') as out:
                out.write(cap.out)

            assert filecmp.cmp(
                f'/tmp/{identifier}.txt',
                stored_fn(identifier, reference_dir),
            ), report_file(identifier, reference_dir)

            shutil.rmtree(output_dir)

        # test focal
        for gamma in (2.0, 0.5):
            identifier = f'u-net_drop0_focal_{gamma}'
            output_dir = f'/tmp/output_{identifier}'

            train.run(
                operation='train',
                model='U-Net',
                data_dir=training_data_dir,
                output_dir=output_dir,
                model_fn=f'{output_dir}/model.weights.h5',
                visualization_path=output_dir,
                nr_epochs=2,
                dropout_rate_hidden=0,
                val_set_pct=0.5,
                monitored_value='val_loss',
                loss_function='focal',
                tensor_shape=(256, 256),
                filter_by_class='1,2',
                seed=1,
                focal_gamma=gamma,
                name=identifier,
                verbose=0,
                summary_line_length=76,
            )

            cap = capsys.readouterr()

            with open(f'/tmp/{identifier}.txt', 'w') as out:
                out.write(cap.out)

            assert filecmp.cmp(
                f'/tmp/{identifier}.txt',
                stored_fn(identifier, reference_dir),
            ), report_file(identifier, reference_dir)

            shutil.rmtree(output_dir)

    def test_003_augmentation(
        self, capsys: pytest.CaptureFixture[str], reference_dir: os.PathLike
    ) -> None:
        """Test the consistency of a small cloud classification sample.

        Test all architectures with and without droput.

        :param capsys: a builtin pytest fixture that ispassed into any test to
                       capture stdin/stdout
        :param reference_dir: directory with this CPU's reference outputs
        """
        training_data_dir = os.path.join(
            '/tmp', 'training_data', 'training_set_clouds_multiclass'
        )

        identifier = 'u-net_drop0_categorical_crossentropy_augment'
        output_dir = f'/tmp/output_{identifier}'

        train.run(
            operation='train',
            model='U-Net',
            data_dir=training_data_dir,
            output_dir=output_dir,
            model_fn=f'{output_dir}/model.weights.h5',
            visualization_path=output_dir,
            nr_epochs=2,
            dropout_rate_hidden=0,
            val_set_pct=0.5,
            monitored_value='val_loss',
            loss_function='categorical_crossentropy',
            tensor_shape=(256, 256),
            filter_by_class='1,2',
            seed=1,
            augment=True,
            force_dataset_generation=True,
            name=identifier,
            verbose=0,
            summary_line_length=76,
        )

        cap = capsys.readouterr()

        with open(f'/tmp/{identifier}.txt', 'w') as out:
            out.write(cap.out)

        assert filecmp.cmp(
            f'/tmp/{identifier}.txt',
            stored_fn(identifier, reference_dir),
        ), report_file(identifier, reference_dir)

        shutil.rmtree(output_dir)
