# Spec Delta

## Purpose

Builds final ground-truth masks from crowdsourced votes, the rover and range masks, and the expert test labels, so no loss or IoU is ever computed on unreliable pixels.

## ADDED Requirements

### Requirement: Vote consensus
The system SHALL combine volunteer masks (`uint8 (H, W)`, values `{0 soil, 1 bedrock, 2 sand, 3 big rock}`, 255 = not labeled by that volunteer) into one `uint8 (H, W)` mask. A pixel receives the winning class only if at least `min_voters` (default 3) volunteers labeled it and the winner holds at least `min_fraction` (default 2/3) of those votes; otherwise it is 255.

#### Scenario: Clear majority
- **WHEN** three volunteers label a pixel 0, 0, 2
- **THEN** the output pixel is 0

#### Scenario: Too few voters
- **WHEN** only two of three volunteers labeled a pixel
- **THEN** the output pixel is 255 under the default `min_voters`

#### Scenario: Unlabeled is not a vote
- **WHEN** volunteers A and B label a pixel 1 and volunteer C leaves it 255
- **THEN** the winning share is computed over the 2 voters, not 3

#### Scenario: No agreement
- **WHEN** three volunteers label a pixel 0, 1, 2
- **THEN** the output pixel is 255

#### Scenario: Entirely unlabeled
- **WHEN** every volunteer mask is 100% 255
- **THEN** the output is a valid all-255 mask and no error is raised

### Requirement: Exact-tie preference
When `min_fraction` is 0.5 or lower and two classes tie, the winner SHALL be chosen in the order sand (2), big rock (3), bedrock (1), soil (0). Under the default 2/3 rule an exact tie SHALL yield 255.

#### Scenario: Lenient tie
- **WHEN** `min_fraction` is 0.5 and votes are soil 2, sand 2
- **THEN** the output pixel is 2

#### Scenario: Default tie
- **WHEN** the default configuration sees votes soil 2, sand 2
- **THEN** the output pixel is 255

### Requirement: Consensus input validation
The system SHALL raise an error for an empty mask list, a non-2-D mask, or masks of differing shapes. Values outside `{0,1,2,3}` SHALL count as not labeled. Memory use SHALL not grow with the number of volunteers.

#### Scenario: Shape mismatch
- **WHEN** one mask is `(1024, 1024)` and another `(512, 512)`
- **THEN** a `ValueError` is raised

#### Scenario: Many volunteers
- **WHEN** an image has 319 volunteer masks
- **THEN** consensus completes using one pass over the masks

#### Scenario: Invalid value
- **WHEN** a mask contains the value 7
- **THEN** that pixel counts as not labeled

### Requirement: Rover and range masks force ignore
The system SHALL set to 255 every pixel where the rover mask (binary, 1 = rover hardware) or the range mask (binary, 1 = beyond 30 m) equals 1. It SHALL count labeled pixels overwritten by the range mask and warn once per image when the count is above zero. Label and masks SHALL share one `(H, W)` or an error is raised.

#### Scenario: Rover pixel
- **WHEN** a pixel is labeled 2 and the rover mask is 1
- **THEN** the output pixel is 255

#### Scenario: Far-field label
- **WHEN** a pixel is labeled 3 and the range mask is 1
- **THEN** the output pixel is 255, the overwritten count is 1, and a warning is emitted

#### Scenario: Rover covers frame
- **WHEN** the rover mask is 1 everywhere
- **THEN** the output is all 255

#### Scenario: Missing range mask
- **WHEN** an image has no range-mask file
- **THEN** a warning names the image and the range step is skipped

#### Scenario: Shape mismatch
- **WHEN** the rover mask shape differs from the label shape
- **THEN** a `ValueError` is raised

### Requirement: Expert test labels
Test masks SHALL be the expert gold masks, where a pixel is labeled only if at least N of 3 experts agreed. N is a configuration value in `{min1, min2, min3}`, default `min2`. Any other value SHALL raise an error.

#### Scenario: Default level
- **WHEN** no level is configured
- **THEN** test masks come from the `min2` gold masks

#### Scenario: Unknown level
- **WHEN** the level `min9` is requested
- **THEN** a `ValueError` is raised

### Requirement: Per-class pixel statistics
The system SHALL report pixel counts for classes 0 to 3 and for 255, with absent classes reported as 0, for any mask.

#### Scenario: Absent class
- **WHEN** a mask has no sand pixels
- **THEN** the sand count is 0

#### Scenario: Counts sum
- **WHEN** counts are computed for an `(H, W)` mask
- **THEN** the five counts sum to `H * W`
