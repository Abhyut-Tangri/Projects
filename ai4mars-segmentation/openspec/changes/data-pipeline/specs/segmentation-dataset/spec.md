# Spec Delta

## Purpose

Provides a PyTorch Dataset that loads Navcam images and normalized masks for a chosen split and returns model-ready tensors, with augmentations that never corrupt the ignore label.

## ADDED Requirements

### Requirement: Sample format
Each item SHALL be a pair `(image, mask)` where `image` is a `torch.float32` tensor of shape `(3, H, W)` and `mask` is a `torch.int64` tensor of shape `(H, W)` with values only in `{0, 1, 2, 3, 255}`. `H` and `W` SHALL equal the configured size (default 512).

#### Scenario: Default shapes and dtypes
- **WHEN** an item is fetched with default configuration
- **THEN** image is `float32 (3, 512, 512)` and mask is `int64 (512, 512)`

#### Scenario: Mask is all ignore
- **WHEN** the underlying mask is 100% 255
- **THEN** the item is returned with an all-255 `int64` mask and no error

#### Scenario: Grayscale source image
- **WHEN** the source image has 1 channel
- **THEN** it is replicated to 3 channels and the output shape is still `(3, H, W)`

### Requirement: Normalization
Image values SHALL be scaled to `[0, 1]` and then normalized with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.

#### Scenario: Known pixel value
- **WHEN** a uniform image of value 255 is loaded
- **THEN** channel 0 equals `(1 - 0.485) / 0.229` within 1e-5

### Requirement: Mask-safe transforms
Mask resizing and any geometric transform SHALL use nearest-neighbor interpolation, and padding SHALL fill masks with 255. Augmentation SHALL NOT introduce any mask value outside `{0,1,2,3,255}`.

#### Scenario: No interpolated values
- **WHEN** a mask containing 0 and 255 is resized and cropped
- **THEN** the output contains no value other than 0 and 255

#### Scenario: Padding is ignore
- **WHEN** an image smaller than the crop size is padded
- **THEN** the padded mask pixels are 255, not 0

### Requirement: Split-dependent augmentation
Train SHALL apply the configured random augmentations (random crop and horizontal flip). Val and test SHALL apply resize and normalization only, so repeated reads return identical tensors.

#### Scenario: Eval determinism
- **WHEN** the same val item is read twice
- **THEN** both image and mask tensors are equal

#### Scenario: Flip keeps alignment
- **WHEN** a train item is flipped
- **THEN** image and mask are flipped together, so a labeled region still overlays the same terrain

### Requirement: Hazard-label survival after downscaling
The system SHALL provide a check reporting how many labeled sand and big-rock pixels in a full-resolution mask remain after resizing to the configured size.

#### Scenario: Thin hazard region
- **WHEN** a 1-pixel-wide big-rock sliver is downscaled by a factor of 2
- **THEN** the report shows the before and after counts, and the after count may be lower

#### Scenario: No hazard pixels
- **WHEN** a mask has no sand or big rock
- **THEN** both counts are 0 and no division error occurs

### Requirement: Missing file handling
The Dataset SHALL raise an error naming the path when an image or its mask file is missing. It SHALL NOT silently skip the sample.

#### Scenario: Missing mask
- **WHEN** an image has no corresponding mask file
- **THEN** a `FileNotFoundError` with the mask path is raised

### Requirement: DataLoader compatibility
Samples SHALL batch with the default PyTorch collate function into `image (B, 3, H, W) float32` and `mask (B, H, W) int64`.

#### Scenario: Batch of four
- **WHEN** a `DataLoader` with `batch_size=4` yields a batch
- **THEN** image is `(4, 3, 512, 512)` and mask is `(4, 512, 512)`
