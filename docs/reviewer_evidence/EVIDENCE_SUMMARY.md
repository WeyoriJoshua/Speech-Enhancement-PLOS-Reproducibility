# Revision evidence summary

This index records the compact, reviewer-facing evidence already verified for the PLOS ONE major revision.

## External OOD integrity

- Frozen external evaluation size: **18,340 cases**
- Unique LibriSpeech utterances: **2,620**
- Target SNRs: **−20, −15, −10, −5, 0, +5, +10 dB**
- Each target SNR contains **2,620 cases**
- Mean absolute target-versus-realized SNR error: **1.861154100783353e-07 dB**
- Maximum absolute target-versus-realized SNR error: **6.398278120656187e-07 dB**
- Common inference protocol: 2.56-s chunks, 0.64-s overlap, linear cross-fade overlap-add.

## Multi-seed replication

The key systems A0, A2, A3, and A5 were evaluated for seeds **42, 2026, and 3407**. Every run contains exactly 18,340 unique cases and 2,620 unique utterances, with matched case sets.

Across the three seeds, A2 remains stronger than A0 on all five aggregate metrics, while A3 remains below A2 on all five aggregate metrics.

## Oracle-SNR intervention

An oracle-SNR intervention was completed for A3. Replacing the estimated SNR with true realized SNR does not recover A2 performance. This supports the revised interpretation that estimator miscalibration is a failure mode but is not sufficient by itself to explain A3 degradation.

## DNS provenance

The exact local noise subset used by the frozen manifest is `DNS-Challenge/datasets/noise`. Its accompanying README states that the noise is from **AudioSet and Freesound**. The broader DNS3 documentation lists DEMAND among resources in the overall challenge ecosystem, but the specific subset used in this experiment documents AudioSet and Freesound only.

The frozen manifest audit contains 18,340 cases, 2,620 utterances, and 2,571 unique noise sources; no DEMAND-labelled source was identified in the used subset.

## Publication-safety note

Machine-specific absolute paths have been removed from public audit artifacts. Large per-case result CSVs and checkpoint binaries will be archived in the final release/DOI package with SHA-256 checksums.
