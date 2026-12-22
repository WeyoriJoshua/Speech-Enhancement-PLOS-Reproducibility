# Frozen manifests

This directory will contain the exact external-evaluation manifest used for the 18,340-case LibriSpeech+DNS stress test.

The archived manifest should preserve stable identifiers for:

- case ID
- utterance ID
- speaker ID
- target SNR
- realized SNR
- clean source
- noise source
- noise offset
- mixture/output identifier

Machine-specific absolute paths should be converted to portable relative identifiers where possible while preserving auditable hashes/mappings.
