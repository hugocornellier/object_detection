/// Object detection inference utilities backed by MediaPipe-style
/// TFLite models (EfficientDet-Lite, SSD MobileNetV2) for Flutter apps.
library;

import 'dart:async';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:io';
// ignore: deprecated_member_use
import 'package:flutter/foundation.dart'
    show LicenseEntry, LicenseEntryWithLineBreaks, LicenseRegistry;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;
import 'package:flutter_litert/native.dart';

import 'src/model_licences.dart';
import 'src/model_loading/object_detection_models.dart';

export 'src/dart_registration.dart';
export 'src/model_loading/object_detection_model_loading.dart';
export 'package:flutter_litert/flutter_litert.dart'
    show
        PerformanceMode,
        PerformanceConfig,
        Accelerator,
        Precision,
        clamp01,
        clip,
        computeLetterboxParams,
        LetterboxParams,
        bgrBytesToSignedFloat32,
        Point,
        BoundingBox,
        CameraFrame,
        CameraFrameConversion,
        CameraFrameRotation,
        prepareCameraFrame,
        prepareCameraFrameFromImage,
        rotationForFrame,
        detectionSize,
        barQuarterTurns,
        FpsCounter,
        weightedNms;

export 'package:opencv_dart/opencv_dart.dart' show Mat, imdecode, IMREAD_COLOR;

part 'src/types_and_consts.dart';
part 'src/util/helpers.dart';
part 'src/object_detector.dart';
part 'src/isolate/object_detector_core.dart';
part 'src/models/object_detection_model.dart';
part 'src/ui/overlay_painters.dart';
part 'src/ui/timing_widgets.dart';
part 'src/ui/demo_controls.dart';
part 'src/labels.dart';
part 'src/model_licence_registration.dart';
