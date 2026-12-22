# A4M matched-strength control

Purpose: separate "adaptive weighting" from "different average adversarial strength".

1. Identify the exact A4 training notebook/script:
   ```
   python SPEECH_PUBLICATION_FINAL_PIPELINE\controls\prepare_A4M_matched_fixed.py --list-only
   ```

2. Patch the exact source, preserving every A4 training choice except the adversarial coefficient and output directory:
   ```
   python SPEECH_PUBLICATION_FINAL_PIPELINE\controls\prepare_A4M_matched_fixed.py --source "FULL_PATH_TO_A4_SOURCE.ipynb"
   ```

3. Inspect `matched_control_sources\A4M_matched_fixed_manifest.json`.
   The patcher prefers an observed A5 training-log mean adversarial weight. If unavailable, it uses the frozen fallback 0.00447 from the earlier A5 VoiceBank summary. You may override it explicitly with `--lambda-fixed`.

4. Run the generated A4M source exactly as A4 was run.

5. Evaluate the trained generator with:
   ```
   python SPEECH_PUBLICATION_FINAL_PIPELINE\controls\eval_custom_generator_batch.py ^
     --name A4M ^
     --checkpoint "D:\...\a4m_matched_fixed_adversarial\best.pt" ^
     --max-new 250
   ```
   Repeat in fresh processes until 18,340 cases are complete, or wrap the command in PowerShell.

Do not claim that A5's behavior is caused by adaptivity until A5 is compared with A4M.