# DNS noise provenance

The frozen external-evaluation manifest uses noise files from the local `DNS-Challenge/datasets/noise` subset.

The accompanying `Readme.md` in that exact directory states:

> Noise is from Audioset and Freesound

The broader DNS Challenge 3 documentation lists DEMAND among resources in the overall challenge ecosystem. However, the specific local subset used by this study documents AudioSet and Freesound as its noise sources.

The frozen manifest audit contains:

- 18,340 cases
- 2,620 utterances
- 2,571 unique noise-source files
- 0 definite DEMAND-labelled sources
- 0 possible DEMAND-labelled sources

Because the original filenames are opaque source identifiers, the manuscript uses the local subset README as the primary provenance evidence and conservatively describes the evaluation as an external distribution-shift/noise-corpus stress test rather than an official DNS Challenge blind-test protocol.
