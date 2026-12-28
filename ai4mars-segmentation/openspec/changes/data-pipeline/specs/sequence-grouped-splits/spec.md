# Spec Delta

## Purpose

Produces train/validation/test splits grouped by rover sequence ID so near-identical consecutive Navcam frames never appear in more than one split, preventing data leakage into evaluation.

## ADDED Requirements

### Requirement: Sequence ID extraction
The system SHALL derive a sequence ID from each image filename. A filename whose sequence ID cannot be parsed SHALL raise an error naming the file; it SHALL NOT be dropped, defaulted, or assigned to a split.

#### Scenario: Valid filename
- **WHEN** a filename in the Navcam naming format is parsed
- **THEN** the same sequence ID is returned on every call

#### Scenario: Unparseable filename
- **WHEN** a filename does not match the expected format
- **THEN** a `ValueError` containing that filename is raised

#### Scenario: Empty image list
- **WHEN** the image list is empty
- **THEN** the split returns three empty splits and no error

### Requirement: Whole-group assignment
Every image sharing a sequence ID SHALL be assigned to the same split. Assignment SHALL never shuffle individual images across groups.

#### Scenario: Group stays together
- **WHEN** a sequence contains 40 images
- **THEN** all 40 are in exactly one of train, val, test

#### Scenario: Single huge group
- **WHEN** one sequence holds more images than the whole target val size
- **THEN** it is placed whole in one split and the achieved ratio is reported

### Requirement: Test set preserved
The shipped test set SHALL be used as the test split unchanged. Only the shipped train set SHALL be divided into train and val, targeting about 85/15 by image count.

#### Scenario: Test unchanged
- **WHEN** the split is built
- **THEN** the test split equals the shipped test image set exactly

#### Scenario: Ratio within tolerance
- **WHEN** the train set is divided
- **THEN** the val share of train+val is 15% ±3 points, otherwise the system fails with an error reporting the achieved ratio

### Requirement: Zero sequence overlap
The system SHALL assert that no sequence ID appears in more than one of train, val and test. Train images whose sequence ID appears in the test set SHALL be dropped, and the number dropped SHALL be reported.

#### Scenario: Train and test share a sequence
- **WHEN** 12 train images share a sequence ID with test images
- **THEN** those 12 are removed from train, the count 12 is reported, and the overlap assertion passes

#### Scenario: All train images overlap test
- **WHEN** every train sequence also appears in test
- **THEN** an error is raised stating that no train data remains

### Requirement: Deterministic seeded split with manifest
Given the same inputs and seed, the system SHALL produce identical splits. It SHALL write a manifest file listing each image path with its split and sequence ID.

#### Scenario: Reproducible
- **WHEN** the split is run twice with seed 42
- **THEN** both manifests are byte-identical

#### Scenario: Different seed
- **WHEN** the split is run with seed 43
- **THEN** the train/val assignment may differ but all overlap and ratio rules still hold
