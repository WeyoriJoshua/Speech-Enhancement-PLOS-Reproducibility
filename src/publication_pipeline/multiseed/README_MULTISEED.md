# Three-seed final experiment

Target systems: A0, A2, A3, A5.  
Frozen seeds: **42, 2026, 3407**.

Seed 42 already exists and is not retrained by this package.

1. Discover exact original training sources:
   ```
   python SPEECH_PUBLICATION_FINAL_PIPELINE\multiseed\prepare_multiseed.py --discover
   ```

2. Review `multiseed_discovery_report.json`. If a system is ambiguous, edit `multiseed_source_registry.json` and set its `selected_source` to the exact original training notebook/script.

3. Prepare seed-specific copies:
   ```
   python SPEECH_PUBLICATION_FINAL_PIPELINE\multiseed\prepare_multiseed.py --prepare
   ```

4. Diff each generated source against the original. The generator intentionally changes only:
   - random seed;
   - output/checkpoint folder token.

5. Run:
   ```
   powershell.exe -ExecutionPolicy Bypass -File SPEECH_PUBLICATION_FINAL_PIPELINE\multiseed\run_multiseed.ps1
   ```

Do not silently change batch size, optimizer, early stopping, segment length, validation protocol, loss weights, or data split between seeds.