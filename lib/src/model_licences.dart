/// The provenance and licence notice of the object_detection model files.
///
/// Not exported. A unit test checks that it equals the NOTICE file at the
/// package root.
library;

/// The text of the package's NOTICE file, registered on Flutter's licence
/// page on the first model load.
const String objectDetectionModelNotice = r'''object_detection
Copyright 2026 Hugo Cornellier

The Dart source code of this package is licensed under the Apache License,
Version 2.0. See LICENSE.

The model files this package uses are not part of the pub.dev package. They are
published as assets of the models-v1 release
(https://github.com/hugocornellier/object_detection/releases/tag/models-v1)
and the two .tflite files are mirrored at
https://huggingface.co/hugocornellier/object_detection-models
(commit a084a89865ea8a349ac8194533958362344b3f1d). Apps that bundle or
download them must keep the notice below.

--------------------------------------------------------------------------------
GOOGLE MEDIAPIPE MODELS (Apache License, Version 2.0)
--------------------------------------------------------------------------------

The following files were created by Google LLC as part of MediaPipe
(https://github.com/google-ai-edge/mediapipe) and are redistributed unmodified
under the Apache License, Version 2.0
(https://www.apache.org/licenses/LICENSE-2.0).

    efficientdet_lite0.tflite
        from https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite
    efficientdet_lite2.tflite
        from https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite
    labelmap.txt
        the labels.txt file embedded in efficientdet_lite0.tflite above,
        extracted and renamed; bytes unchanged. The same 90 class names are
        compiled into this package as the Dart constant
        kObjectDetectionLabels.

The MediaPipe source repository carries no NOTICE file of its own.

EfficientDet: Mingxing Tan, Ruoming Pang, Quoc V. Le, "EfficientDet: Scalable
and Efficient Object Detection", CVPR 2020, https://arxiv.org/abs/1911.09070.
Reference implementation: https://github.com/google/automl (Apache-2.0).

Training data: COCO (https://cocodataset.org/#termsofuse). The COCO
annotations are licensed under CC BY 4.0; the images remain under their own
Flickr licences.
''';
