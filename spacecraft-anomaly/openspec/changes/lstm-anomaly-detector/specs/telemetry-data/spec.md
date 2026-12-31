# Spec Delta

## Purpose

Provides checked, leak-free spacecraft telemetry and expert anomaly labels to the rest of the project.

## ADDED Requirements

### Requirement: Channels load in a fixed format
The system SHALL load each channel as train and test arrays of shape (time, features), float32, with 25 features for SMAP and 55 for MSL, where column 0 is the sensor reading and the rest are command inputs.

#### Scenario: Wrong shape or bad values
- **WHEN** a file is missing, has the wrong feature count, or contains NaN or infinite values
- **THEN** loading stops with an error naming the channel and the problem

### Requirement: Labels are validated
The system SHALL read anomaly intervals as inclusive test-set indices with a class of `point` or `contextual`, and MUST merge duplicate rows for a channel by taking the union of their intervals.

#### Scenario: Duplicate channel row
- **WHEN** channel P-2 appears twice with overlapping intervals
- **THEN** it is loaded once with a single merged interval

#### Scenario: Interval past the end of the data
- **WHEN** a labeled interval falls outside the test array
- **THEN** loading stops with an error naming the channel

### Requirement: Splits follow time
The system SHALL fit models on the first 80% of each channel's training data, use the last 20% for validation, and use test data only for scoring.

#### Scenario: No overlap
- **WHEN** the split is built
- **THEN** no time step is in more than one of fit, validation and test

#### Scenario: Channel too short
- **WHEN** a segment is shorter than one input window plus the prediction horizon
- **THEN** the channel is reported as skipped with the reason, and is not silently dropped
