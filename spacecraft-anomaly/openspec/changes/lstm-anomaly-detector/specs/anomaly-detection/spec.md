# Spec Delta

## Purpose

Learns each sensor's normal behaviour and flags the time intervals where readings depart from it.

## ADDED Requirements

### Requirement: Normal behaviour is learned per channel
The system SHALL predict future readings of each channel from its recent readings and command inputs, fitting only on that channel's fit split.

#### Scenario: Repeatable training
- **WHEN** a channel is trained twice with the same seed on the CPU
- **THEN** both runs produce the same predictions within numerical tolerance

#### Scenario: Constant channel
- **WHEN** a channel's training reading never changes
- **THEN** training and scoring complete without NaN values

### Requirement: Errors become flagged intervals
The system SHALL output, for each channel, sorted non-overlapping inclusive test-index intervals with a severity score, without reading any labels.

#### Scenario: Sudden spike
- **WHEN** a large short spike is added to an otherwise well-predicted signal
- **THEN** an interval covering the spike is flagged

#### Scenario: Nothing unusual
- **WHEN** prediction errors are zero everywhere
- **THEN** no interval is flagged
