# Spec Delta

## Purpose

Measures how well flagged intervals match the expert labels, in a way that cannot flatter a weak detector.

## ADDED Requirements

### Requirement: Event-level scoring
The system SHALL count a labeled anomaly as found if any flagged interval overlaps it, count a flagged interval overlapping no label as a false alarm, and report precision, recall and F1 overall, per spacecraft, and recall per anomaly class.

#### Scenario: No flags at all
- **WHEN** a detector flags nothing
- **THEN** recall and F1 are 0 and precision is reported as undefined

### Requirement: Flag-everything behaviour is exposed
The system SHALL also report point-by-point F1 and the fraction of test time flagged, and MUST NOT use point adjustment in any headline score.

#### Scenario: One giant interval
- **WHEN** a detector flags the entire test series
- **THEN** the report shows 100% of time flagged and a low point-by-point F1

### Requirement: Fair comparison
The system SHALL score a fixed-limit detector, a linear predictor and a random detector on the same split, and report mean and spread over at least 3 seeds for every method that uses randomness.

#### Scenario: Missing results
- **WHEN** some channels or seeds failed to run
- **THEN** the report lists them and marks the totals as incomplete

### Requirement: Synthetic faults are kept separate
The system SHALL measure detection of injected drifts and spikes on validation data and present those numbers apart from the expert-labeled results, marked synthetic.

#### Scenario: Report layout
- **WHEN** the report is generated
- **THEN** no table mixes synthetic and expert-labeled scores
