# Spec Delta

## Purpose

Turns the shipped AI4Mars labels and auxiliary masks into final ground-truth masks that use only the four terrain classes and an ignore value, so no loss or IoU is ever computed on unreliable pixels.

## ADDED Requirements

### Requirement: Output class vocabulary
The normalizer SHALL return a 2-D `uint8` array of shape `(H, W)` whose values are only in `{0, 1, 2, 3, 255}`, where 0 = soil, 1 = bedrock, 2 = sand, 3 = big rock, 255 = ignore. Any other input value SHALL be mapped to 255.

#### Scenario: Valid labels pass through
- **WHEN** a label mask contains only values `{0,1,2,3,255}`
- **THEN** the output has identical values and shape `(H, W)`, dtype `uint8`

#### Scenario: Unknown value becomes ignore
- **WHEN** a label mask contains a pixel with value 7
- **THEN** that pixel is 255 in the output

#### Scenario: Entirely ignored mask
- **WHEN** every pixel in the input label is 255
- **THEN** the output is a valid all-255 mask of the same shape and no error is raised

### Requirement: Rover mask forces ignore
The normalizer SHALL set to 255 every pixel where the rover mask equals 1, regardless of its label.

#### Scenario: Rover pixel labeled as terrain
- **WHEN** a pixel has label 2 (sand) and rover mask 1
- **THEN** the output pixel is 255

#### Scenario: Rover covers whole frame
- **WHEN** the rover mask is 1 everywhere
- **THEN** the output is all 255

### Requirement: Range mask forces ignore
The normalizer SHALL set to 255 every pixel where the range mask equals 1 (beyond 30 m). It SHALL count how many previously labeled pixels (value in `{0,1,2,3}`) were overwritten and emit one warning per image when that count is greater than zero.

#### Scenario: Far-field labeled pixel
- **WHEN** a pixel has label 3 (big rock) and range mask 1
- **THEN** the output pixel is 255 and the overwritten count increases by 1

#### Scenario: No far-field labels
- **WHEN** all range-masked pixels are already 255
- **THEN** no warning is emitted and the overwritten count is 0

### Requirement: Mask shape agreement
The normalizer SHALL raise an error when the label, rover mask and range mask do not all have the same `(H, W)`.

#### Scenario: Shape mismatch
- **WHEN** the label is `(1024, 1024)` and the rover mask is `(512, 512)`
- **THEN** a `ValueError` is raised and no output is produced

### Requirement: Configurable agreement level
The system SHALL select the label version by a configuration value in `{min1, min2, min3}`. By default it SHALL use the shipped 2-of-3 labels for train and the expert full-agreement labels for val and test. It SHALL fail with a clear error when the requested level is unavailable for a split.

#### Scenario: Default levels
- **WHEN** no agreement level is configured
- **THEN** train images load the shipped train labels and val/test images load the expert labels

#### Scenario: Unavailable level
- **WHEN** `min3` is requested for a split that has no `min3` labels
- **THEN** a `ValueError` naming the split and level is raised

### Requirement: Per-class pixel statistics
The system SHALL report, for a chosen agreement level and split, the pixel count of each class in `{0,1,2,3}` and of 255, so the loss of rare hazard classes (sand, big rock) at stricter levels is visible.

#### Scenario: Counts sum to total
- **WHEN** statistics are computed over N images of size `(H, W)`
- **THEN** the five counts sum to `N * H * W`

#### Scenario: Class absent
- **WHEN** no pixel in the set is sand
- **THEN** the sand count is reported as 0, not omitted
