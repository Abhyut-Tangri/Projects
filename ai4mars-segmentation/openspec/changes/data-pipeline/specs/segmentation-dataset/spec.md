# Spec Delta

## Purpose

Provides a PyTorch Dataset that loads Navcam images and final masks for a chosen split and returns model-ready tensors, with augmentations that never corrupt the ignore label.

## ADDED Requirements

### Requirement: File resolution
Each manifest row SHALL resolve to an image (`edr/<key>.JPG`), rover mask (`mxy`), range mask (`rng-30m`) and label. Train and val labels are the consensus masks; test labels are the expert gold masks at the configured level. A missing image or label file SHALL raise an error naming the path.

#### Scenario: Train row
- **WHEN** a train row is resolved
- **THEN** its label path is the consensus mask for that key

#### Scenario: Missing label
- **WHEN** the label file does not exist
- **THEN** a `FileNotFoundError` with that path is raised

### Requirement: Sample format
Each item SHALL be `(image, mask)` with `image` a `torch.float32` tensor of shape `(3, H, W)` and `mask` a `torch.int64` tensor of shape `(H, W)` whose values are only in `{0, 1, 2, 3, 255}`. `H` and `W` SHALL equal the configured size (default 512).

#### Scenario: Default shapes and dtypes
- **WHEN** an item is fetched with default configuration
- **THEN** image is `float32 (3, 512, 512)` and mask is `int64 (512, 512)`

#### Scenario: All-ignore mask
- **WHEN** the underlying mask is 100% 255
- **THEN** the item is returned with an all-255 `int64` mask and no error

#### Scenario: Grayscale source
- **WHEN** the image has 1 channel (Navcam images are grayscale)
- **THEN** it is replicated to 3 channels

### Requirement: Normalization
Pixel values SHALL be scaled to `[0, 1]` then normalized with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.

#### Scenario: Known value
- **WHEN** a uniform image of value 255 is loaded
- **THEN** channel 0 equals `(1 - 0.485) / 0.229` within 1e-4

### Requirement: Mask-safe transforms
Resizing and geometric transforms SHALL use nearest-neighbor interpolation for masks, padding SHALL fill masks with 255, and the rover and range masks SHALL be applied at full resolution before any resize.

#### Scenario: No interpolated values
- **WHEN** a mask containing 0 and 255 is resized and cropped
- **THEN** the output contains no value other than 0 and 255

#### Scenario: Padding
- **WHEN** an image smaller than the target size is padded
- **THEN** padded mask pixels are 255, not 0

#### Scenario: Rover pixels
- **WHEN** the rover mask is 1 on the left half of a labeled image
- **THEN** the left half of the output mask is 255

### Requirement: Split-dependent augmentation
Train SHALL apply a random resized crop and a horizontal flip. Val and test SHALL apply resize and normalization only, so repeated reads are identical.

#### Scenario: Eval determinism
- **WHEN** the same val item is read twice
- **THEN** image and mask tensors are equal

#### Scenario: Aligned flip
- **WHEN** a train item is flipped
- **THEN** image and mask are flipped together

### Requirement: Hazard-label survival report
The system SHALL report sand and big-rock pixel area before and after the nearest-neighbor downscale, and in how many images each hazard class disappears entirely.

#### Scenario: Thin hazard region
- **WHEN** a 1-pixel-wide big-rock line is downscaled by 2
- **THEN** it either vanishes or is counted at inflated area, and the report shows both numbers

#### Scenario: No hazards
- **WHEN** a mask has no sand or big rock
- **THEN** both counts are 0 and no error occurs

### Requirement: DataLoader compatibility
Samples SHALL batch with the default collate function into `image (B, 3, H, W) float32` and `mask (B, H, W) int64`.

#### Scenario: Batch of four
- **WHEN** a `DataLoader` yields `batch_size=4`
- **THEN** image is `(4, 3, 512, 512)` and mask is `(4, 512, 512)`
