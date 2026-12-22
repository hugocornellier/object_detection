## 2.0.3

* Requires dartcv4 2.3.3 or newer, which fixes a rare random crash in OpenCV
  calls such as resize (memory freed too early, opencv_dart issue #464).
* Apps whose `pubspec.lock` holds an older dartcv4 get the fix with
  `flutter pub upgrade`. No API change.

## 2.0.2

* Uses the model loading core in flutter_litert 4.5.0; the package's own copy
  is removed. No breaking change.
* Large model files download better: on native platforms a download streams
  to a file on disk instead of memory, and a cut download resumes where it
  stopped, also after the app is closed and opened again.
* New, optional: `headerTimeout:` and `onCacheWriteFailed:` on
  `ObjectModels.download()` and `ObjectModels.bundledThenDownload()`, and
  `loadFile` and `importFile` (see "Model loading types for packages" in
  flutter_litert's README).
* `ModelException`, `ModelErrorReason`, `ModelFile` and the other shared
  model loading names now come from flutter_litert, so an app that imports
  two detection packages built on flutter_litert 4.5.0 no longer needs a
  prefix for them.
* Shorter pubspec description.
* Depends on `flutter_litert` ^4.5.0.
* Example: camera_desktop 3.0.0. Windows camera overlays are no longer
  mirrored a second time, since 3.0.0 mirrors Windows frames like macOS and
  Linux. The live camera keeps asking for BGRA frames on desktop.

## 2.0.1

* No more `crypto`, `http` or `path_provider` dependency. The SHA-256 check
  is built in, downloads use `dart:io`'s `HttpClient` on native platforms and
  the browser's `fetch` on the web, and the cache folder is found without a
  plugin.
* Breaking for code that passed `httpClient:` to `ObjectModels.download()`
  or `ObjectModels.bundledThenDownload()`: it is replaced by `fetcher:`, a
  `ModelFetcher` (one GET returning the status code, the content length and
  the body as a byte stream). Wrap your own HTTP client in a `ModelFetcher`
  to keep using it; see "fetcher" in the README.
* The download cache moved on Windows and Linux (on Android, iOS and macOS
  it is the same folder as before): Windows
  `%LOCALAPPDATA%\<executable name>`, Linux `$XDG_DATA_HOME` or
  `~/.local/share` plus the executable name, each followed by
  `object_detection/models-v1`. Files cached by 2.0.0 there are downloaded
  once more; the old folder is left on disk.
* Download progress now updates while each file arrives on the web too.
* `clearCache()` now removes only the package's own model files (before, it
  removed every file in the cache folder, including a folder passed as
  `cacheDirectory`).
* The README documents every model loading option: the `download_models`
  flags and how `--auto` decides, every `ObjectModels.download()` option, the cache
  folder on each platform, every error reason with what to do, and the
  platform notes.
* Depends on `flutter_litert` ^4.4.0.

## 2.0.0

Choose how the models are obtained: bundled at build time (the default),
downloaded at runtime, or from your own source.

### Breaking

* **The package no longer ships the model files.** `efficientdet_lite0.tflite`
  and `efficientdet_lite2.tflite` (37 MB together) are no longer in the
  pub.dev package. Before the first run, bundle the ones your app uses with
  `dart run object_detection:download_models` (see "Getting the models" in
  the README), or download them at runtime. Without either, `initialize()`
  throws an `ObjectModelException` (reason `notBundled`) whose message gives
  the command to run.
* `ObjectDetector.create`, `ObjectDetector.initialize` and
  `ObjectDetection.create` take a new `ObjectModels? models` argument. Null
  (the default) means `ObjectModels.bundled()`: the files bundled in your
  app's `assets/object_detection/models/`, with no network.
* The class names are compiled into the package as `kObjectDetectionLabels`.
  `loadLabelMap()` returns that list and no longer reads the
  `labelmap.txt` asset, which the package no longer declares.
* `ObjectDetection.create` reads the model through `models` instead of
  `Interpreter.fromAsset('packages/object_detection/assets/models/...')`.
  Code that loaded those package asset paths itself must load the bytes
  through `ObjectModels` (or its own copy) and use
  `ObjectDetection.createFromBuffer`.

### Fixed

* EfficientDet anchors now match MediaPipe; detection accuracy improves
  substantially; box outputs change. The anchor generator used
  `4 * 2^level / inputSize` as the base anchor side and `2^level / inputSize`
  as the cell spacing; MediaPipe's anchors (the `FixedAnchor` list stored in
  each model's metadata) use `3 / fm` and `1 / fm`, where `fm` is the feature
  map size of the level. Boxes were too large and, on the coarsest level,
  off-centre. On 1250 COCO val2017 images, person AP goes from 0.104 to 0.344
  (Lite0) and from 0.113 to 0.437 (Lite2). Scores and classes are unchanged;
  box coordinates, and so which boxes survive NMS, change.
  `generateEfficientDetAnchors` and `generateEfficientDetAnchorsFlat` now
  return those anchors (`anchorScale` defaults to 3.0 and is relative to the
  feature map cell).

### New

* `ObjectModels`, with four ways to get the files:
  `ObjectModels.bundled()` (default), `ObjectModels.download()` (downloaded on
  first use, SHA-256 checked and cached; `download(files, onProgress:)`,
  `missing`, `isAvailable`, `remove`, `clearCache`),
  `ObjectModels.bundledThenDownload(allowedModels: {...})` and
  `ObjectModels.custom((file) => ...)`. `ObjectModels.files` lists every
  file with its size and SHA-256; `ObjectModels.defaultHosts` the hosts.
* `ObjectModelException` with a `ModelErrorReason` (`notBundled`,
  `notAllowed`, `offline`, `timeout`, `notFound`, `httpError`,
  `checksumMismatch`, `cacheWriteFailed`) and every attempt made.
* `ObjectDetector.modelFilesFor(model: ...)`: the file a configuration loads.
* `dart run object_detection:download_models`: with no flags it scans your
  `lib/` and bundles only the models your code uses (`--auto`); `--models
  a,b`, `--all`, `--list`, `--out`, `--force` and `--no-pubspec` choose
  explicitly. It verifies every file and adds the asset folder to your
  `pubspec.yaml`.
* Only the model you configure is loaded (Lite0 or Lite2).
* The model notices are added to Flutter's licence page (`showLicensePage`)
  the first time a model is loaded.

### Migration

```bash
# From your app's root folder: bundle the models your code uses.
dart run object_detection:download_models
```

```dart
// Unchanged: reads the bundled files.
final detector = await ObjectDetector.create();

// Or download at runtime instead of bundling:
final models = ObjectModels.download();
await models.download(ObjectDetector.modelFilesFor(), onProgress: (p) {
  print('${(p.fraction * 100).round()}%');
});
final detector = await ObjectDetector.create(models: models);
```

Runtime downloads need the INTERNET permission in Android release builds and
`com.apple.security.network.client` in sandboxed macOS apps. On the web the
downloads come from `raw.githubusercontent.com` and Hugging Face, which send
CORS headers.

### Model sources and licences

* **Model sources and licences are now documented.** The README has a new
  "Model sources and licences" table and the package has a `NOTICE` file. Both
  EfficientDet-Lite models are Google MediaPipe models under Apache 2.0, as
  before; nothing about their licence changed. The table now also credits the
  COCO training data (annotations CC BY 4.0) and records that `labelmap.txt`
  is the label file embedded in Google's `efficientdet_lite0.tflite`. Apps that
  bundle or download the models should show the `NOTICE` in their licences
  screen.
* The models themselves are unchanged (same bytes and SHA-256 as 1.x), now
  hosted on the `models-v1` GitHub release with a Hugging Face mirror.
* The EfficientDet paper PDF is no longer in the repository (arXiv's licence
  does not cover redistribution); the README links
  [arXiv 1911.09070](https://arxiv.org/abs/1911.09070) instead.

## 1.1.2

* Ready for Flutter 3.50: the package analyzes clean again now that
  Flutter deprecates `package:flutter/material.dart`, so pub.dev keeps its
  static analysis points.
* Removed the plugin's unused Android Gradle project. Android has always
  used the Dart plugin class, so the Gradle project was never built. This
  clears pub.dev's "Legacy Kotlin configuration" note.
* The example app builds on Flutter 3.50 (Gradle 9.5.0, AGP 9.3.1,
  Kotlin 2.4.20).
* Depend on `flutter_litert ^4.1.1` (was `^3.9.2`). This package's API is
  unchanged, but flutter_litert 4.x needs Android `minSdk` 24 and iOS 15.0,
  Flutter's defaults for new apps.
* Android: flutter_litert 4.0.0 removed the Interpreter GPU delegate, so
  `PerformanceConfig.gpu()` runs XNNPACK there. Use `useCompiledModel: true`
  for the GPU on Android.
* No API changes.

## 1.1.1

* `detectFromCameraImage` now reads a desktop frame's byte order from
  `CameraImage.format.raw` instead of assuming BGRA only on macOS, so camera
  streams decode correctly on camera_desktop 2.0.0 (BGRA on every desktop
  platform) as well as 1.x (RGBA on Linux and Windows). Linux and Windows
  frames from camera_desktop 2.0.0 were previously decoded with red and blue
  swapped. Other `format.raw` values keep the old default, and an explicit
  `isBgra` still wins, so drop any `isBgra: Platform.isMacOS` you pass.
* Depend on `flutter_litert ^3.9.2`, which provides the frame-based default.
* The example app depends on `camera_desktop ^2.0.0`.
* No API changes apart from a `@visibleForTesting` `testMatFromCameraFrame`
  helper for the package's own tests.

## 1.1.0

* Depend on `flutter_litert ^3.9.1`, which updates Android's CompiledModel
  runtime to LiteRT Next 2.2.0.
* The example app depends on `camera_desktop ^1.2.2`.
* No API changes.

## 1.0.0

* First stable release. The API has been unchanged across the 0.4.x line and is
  now considered settled, so this is a version-number change rather than a
  functional one, published alongside the fix below.
* **Fixed: a cropped `cv.Mat` passed to `detectFromMat` returned no detections.**
  `Mat.data` ignores row stride, so a non-continuous Mat, which is what
  `mat.region(...)` returns, was read as though its rows were tightly packed
  and arrived scrambled. Passing a cropped view produced zero detections or
  nonsense labels; the same crop with `.clone()` worked. Non-continuous input
  is now packed automatically, so no `.clone()` is needed at the call site.
  `face_detection_tflite`, `pose_detection` and `hand_detection` already
  guarded against this; this brings the remaining packages in line.

* Depend on `flutter_litert ^3.9.0`, `opencv_dart ^2.2.2`, and `dartcv4 ^2.3.1`.
  The direct `dartcv4` constraint exists only so resolution can never keep a
  `dartcv4` release whose iOS CMake hook hardcodes a 12.0 deployment target,
  which Xcode 27 rejects; no Dart source imports it.
* Also require `hooks ^2.0.0`. The `dartcv4 2.3.1` link hook uses the hooks 2.x
  `LinkInput` API but still accepts hooks 1.x, so a lockfile that kept hooks
  1.x failed every profile and release build with a `recordedUses` compile
  error. The floor makes `pub get` move `hooks` forward (and with it
  `code_assets` and `objective_c`). No Dart source imports it either.
* Raise the floors to Dart 3.10 and Flutter 3.47.5. Earlier Flutter releases
  pin `meta 1.18.0` through `flutter_test`, which cannot coexist with
  `dartcv4 2.3.1`.
* Building for iOS with Xcode 27 needs an iOS 15 deployment target. Set the
  Runner target (and `platform :ios` in the Podfile) to 15.0 or newer and add
  this to the app's `pubspec.yaml`; hook user-defines are only honoured from
  the root package, so a dependency cannot supply it for you:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  Run `flutter clean` afterwards so the cached OpenCV build is regenerated.
* Remove the unused direct `meta` dependency.
* Verified with the hosted `flutter_litert 3.9.0` on macOS 27, Xcode 27, and
  the iOS 27 simulator.

## 0.4.0

* **Default precision is now `Precision.fp32` instead of `fp16`.** This changes
  numeric output. `flutter_litert` 3.8.0 changed its own default for the same
  reason: across 29 published detection models measured on five GPUs, fp16
  matched a plain-CPU reference for only about a fifth of them, while fp32
  matched every model that compiled. These graphs emit pixel-space coordinates
  and landmark positions, and fp16 carries about three decimal digits of
  mantissa, so the error lands directly on output geometry. The cost is real and
  worth stating plainly: fp32 is a median 29.9% slower on GPU across those five
  GPUs, with Apple M4 the lone exception at 6.5% faster. Pass
  `precision: Precision.fp16` explicitly to restore the previous behaviour,
  ideally per model and validated on your target GPU.
* Pin `flutter_litert` to `^3.8.0`.
* Add the LiteRT Next `CompiledModel` engine as an opt-in alternative to the
  `Interpreter` path, matching `face_detection_tflite`, `pose_detection` and
  `hand_detection`. `ObjectDetector.create` / `initialize` and
  `ObjectDetection.createCompiledFromBuffer` take `useCompiledModel`,
  `accelerators` and `precision`. Default remains the `Interpreter` path.
  Measured end-to-end on macOS (Apple Silicon): Lite0 1.3-2.1x faster, Lite2
  2.8-3.3x faster.
* The compiled engine uses `TensorBufferMode.hostMemory` and the
  `writeInput` / `dispatch` / `readOutput` zero-copy path, so the detection
  heads (~1.8M floats per frame for Lite0, ~3.4M for Lite2) are decoded as
  views of model-owned memory instead of being copied into fresh Dart lists.
  Measured 1.4x faster than the managed-buffer `runAsync` path. Falls back to
  managed buffers where host memory is unavailable.
* Preprocessing now uses OpenCV's SIMD `cvtColor` + `convertTo` kernels rather
  than a per-pixel Dart loop, via the new `bgrMatToSignedFloat32`. Measured
  4.1-4.5x faster at the tensor-conversion step, numerically equivalent to the
  scalar path (max absolute difference of one float32 ULP).
* `convertImageToTensor` skips `cv.resize` when the source already matches the
  target geometry and skips `cv.copyMakeBorder` when the letterbox is empty.
* The detection isolate reuses one input tensor buffer for its whole life
  instead of allocating 1.2 MB (Lite0) or 2.4 MB (Lite2) per frame.
  `ObjectDetection.newInputBuffer()` exposes the same for direct API users.
* Anchors are generated into a flat `Float32List` instead of one `List<double>`
  per anchor (19 206 of them for Lite0, 37 629 for Lite2), and the decode loop
  seeds its argmax at the score threshold and writes survivors into reusable
  typed scratch buffers. Measured 1.2x faster at the decode step, with
  identical output. New `generateEfficientDetAnchorsFlat`;
  `generateEfficientDetAnchors` is unchanged and now delegates to it.
* Add `ObjectDetection.usesCompiledModel` and
  `ObjectDetection.activeAccelerators` so callers can see which engine and
  accelerators a model actually compiled to.
* Re-export `Accelerator` and `Precision` from `flutter_litert`.
* Add a benchmark suite to the example: end-to-end and per-stage timings,
  invoke-vs-decode-vs-NMS attribution, a delegate/engine sweep, and an
  engine A/B that asserts the two engines agree. Each emits `BENCH_JSON`.
* The example app now defaults to the `CompiledModel` engine and carries a
  `CM` / `Interpreter` badge on all three screens that switches engines live,
  matching the face, pose and hand demos. Detector creation falls back to the
  `Interpreter` engine if `CompiledModel` cannot be created on the device, and
  the badge reports the engine actually in use. The package default is
  unchanged, so adding `object_detection` to an app never silently switches
  its inference engine.
* Warm the detector with one throwaway inference on creation. Without it the
  first timing shown after an engine switch is a cold `CompiledModel` number
  (Metal shader compilation) measured against a warm `Interpreter` one, which
  made the faster engine read as several times slower. Observed on Lite2:
  140 ms cold vs 39 ms warmed, against 41 ms for the interpreter.
* The badge names the engine (`CM` / `Interpreter`) rather than a delegate.
  The other demos label this axis `CM` / `XNN`, but XNNPACK is only the
  interpreter path's delegate on desktop and Android; on iOS it is Metal, so
  an `XNN` label is wrong there.

## 0.3.0

* Fix confidence decoding for both bundled EfficientDet-Lite variants. Their
  class tensors are already produced by a TFLite `LOGISTIC` op; scores and
  thresholds are now used directly instead of applying sigmoid a second time.
  This removes widespread false positives and restores calibrated confidence
  values.
* Bump `ObjectDetector.modelVersion` because postprocessing output changes for
  the same input bytes.
* Add real-model regressions for Lite0 and Lite2 blank/uniform inputs.
* **Breaking:** trim the `flutter_litert` convenience re-export surface. Removed
  16 symbols that this package never used and never documented: `createNHWCTensor4D`,
  `fillNHWC4D`, `allocTensorShape`, `flattenDynamicTensor`, `sigmoid`,
  `sigmoidClipped`, `bgrBytesToRgbFloat32`, `packYuv420`, `YuvPlane`,
  `YuvLayout`, `PackedYuv`, `CameraPlane`, `coverFitScaleOffset`,
  `drawLandmarkMarker`, `drawSkeletonConnections`, `drawBoundingBoxOutline`. If
  you relied on any of these, import them directly from
  `package:flutter_litert/flutter_litert.dart`.
* Deprecate `OutputTensorInfo`, `collectOutputTensorInfo` and
  `testCollectOutputTensorInfo`. They are byte-identical to copies in
  `face_detection_tflite` and are not called anywhere in this package outside
  their own test hook; `flutter_litert` 3.6.0 provides `collectOutputShapes`,
  which returns shapes without materializing tensor buffers. Deprecated rather
  than removed, since they are public via `part`.
* Update flutter_litert -> 3.6.0.
* Expand the README live camera section with the full production pipeline
  (frame throttling, orientation handling, cover-fit overlay mapping).

## 0.2.3

* Update flutter_litert -> 3.5.0

## 0.2.2

* Update flutter_litert -> 3.4.1 (web `CompiledModel` WebGPU compile watchdog: a compile attempt that never settles now falls back to WASM instead of hanging). No API change.

## 0.2.1

* Update flutter_litert -> 3.3.1

## 0.2.0

* Update flutter_litert -> 3.2.0
* Import native-only flutter_litert APIs via `package:flutter_litert/native.dart` so they resolve under static analysis (flutter_litert 3.2.0 moved `InterpreterFactory`, `IsolateWorkerBase`, and `TensorFloat32Views` behind the native conditional export). No runtime or API change.

## 0.1.2

* Update flutter_litert -> 3.1.1

## 0.1.1

* Update flutter_litert -> 2.8.3

## 0.1.0

* Update flutter_litert -> 2.8.0
* Complete Swift Package Manager migration: example apps build via SPM without CocoaPods

## 0.0.8

* Remove unused Darwin podspecs for Dart-only iOS/macOS plugin registration.

## 0.0.7

* Update flutter_litert -> 2.5.8
 
## 0.0.6

* Update flutter_litert -> 2.5.5

## 0.0.5

* Update flutter_litert to 2.5.3

# 0.0.4

* Update flutter_litert -> 2.5.2

# 0.0.3

* Update flutter_litert -> 2.5.0

# 0.0.2

* Update flutter_litert -> 2.4.1

# 0.0.1 (2026-04-27)

* Initial release.
* On-device object detection over 80 COCO classes.
* Two model variants: EfficientDet-Lite0 (default, 320×320) and EfficientDet-Lite2 (448×448).
* Per-call options: `scoreThreshold`, `maxResults`, `categoryAllowlist`, `categoryDenylist`.
* Background isolate for inference; UI thread is never blocked.
* Image input variants: encoded bytes, file path, `cv.Mat`, raw pixel bytes, `CameraImage`, `CameraFrame`.
* Hardware-accelerated by default: Metal on iOS, XNNPACK elsewhere.
* Cross-platform: Android, iOS, macOS, Windows, Linux.
