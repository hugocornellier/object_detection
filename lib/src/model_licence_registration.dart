part of '../object_detection.dart';

bool _modelLicencesRegistered = false;

/// Adds the model files' NOTICE to Flutter's licence page (`showLicensePage`),
/// once, on the package's first model load.
///
/// Flutter collects only a package's LICENSE file, so the model notices are
/// registered here instead of being appended to LICENSE.
void _registerModelLicences() {
  if (_modelLicencesRegistered) return;
  _modelLicencesRegistered = true;
  LicenseRegistry.addLicense(
    () => Stream<LicenseEntry>.value(
      const LicenseEntryWithLineBreaks(<String>[
        'object_detection models',
      ], objectDetectionModelNotice),
    ),
  );
}
