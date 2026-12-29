# Spec Delta

## Purpose

Produces train/validation/test splits grouped by rover sequence ID so near-identical consecutive Navcam frames never appear in more than one split, preventing data leakage into evaluation.

## ADDED Requirements

### Requirement: Sequence ID extraction
The system SHALL derive a sequence ID from each filename as the `F<site/drive>` plus instrument token (`NCAM`, `CCAM` or `AUT_`) plus sequence number segment, for example `F0300938NCAM00354`. A filename that does not match SHALL raise an error naming the file; it SHALL NOT be dropped, defaulted, or assigned to a split.

#### Scenario: Valid filenames
- **WHEN** `NLB_449613294EDR_F0300938NCAM00354M1_12925_T0_SOL587_x.png` is parsed
- **THEN** the sequence ID is `F0300938NCAM00354`, identically on every call

#### Scenario: Other instrument tokens
- **WHEN** a filename contains `F0671762CCAM01913` or `F0020000AUT_04096`
- **THEN** the full segment is returned as the sequence ID

#### Scenario: Unparseable filename
- **WHEN** a filename does not match the format
- **THEN** a `ValueError` containing that filename is raised

#### Scenario: Empty image list
- **WHEN** the image list is empty
- **THEN** three empty splits are returned and no error is raised

### Requirement: Test set preserved
The 322 expert-labeled images SHALL be the test split unchanged. Only the training images SHALL be divided into train and val.

#### Scenario: Test unchanged
- **WHEN** the split is built
- **THEN** the test split equals the expert-labeled image set exactly

### Requirement: Training images without supervision excluded
Training images whose consensus mask is 100% 255 SHALL be excluded from train and val, and their count SHALL be reported.

#### Scenario: All-ignore image
- **WHEN** an image's consensus mask has no labeled pixel
- **THEN** it appears in no split and the exclusion count increases by 1

### Requirement: Whole-sequence assignment
Every image sharing a sequence ID SHALL land in the same split, targeting a val share of 15% of train+val images within a tolerance of ±3 points. If the tolerance cannot be met the system SHALL fail with an error reporting the achieved ratio.

#### Scenario: Group stays together
- **WHEN** a sequence contains 40 images
- **THEN** all 40 are in exactly one split

#### Scenario: One huge group
- **WHEN** one sequence holds most of the images
- **THEN** a `ValueError` reports the achieved val fraction instead of a silent skew

### Requirement: Zero sequence overlap
No sequence ID SHALL appear in more than one of train, val and test. Train images whose sequence ID appears in test SHALL be dropped and the count reported.

#### Scenario: Train and test share a sequence
- **WHEN** 9 train images share a sequence ID with test images
- **THEN** those 9 are dropped, the count 9 is reported, and the overlap assertion passes

#### Scenario: Everything overlaps
- **WHEN** every train sequence also appears in test
- **THEN** an error states that no train data remains

### Requirement: Deterministic split with manifest
The same inputs and seed SHALL give identical splits. The system SHALL write a manifest with one row per image: key, split, sequence ID.

#### Scenario: Reproducible
- **WHEN** the split is run twice with seed 42
- **THEN** both manifests are identical

#### Scenario: Different seed
- **WHEN** seed 43 is used
- **THEN** the train/val assignment may differ and all overlap and ratio rules still hold
