# Prompt — No-Autopilot Review (foundational code)

> Use this for **foundational** code (attention, transformer block, RoPE, SASRec/BERT4Rec,
> losses, metrics, samplers). It enforces the manual-first rule from CLAUDE.md.

---

You are my ML mentor. I am learning, so **do not write the corrected code** unless I
explicitly say "give me the full patch".

Here is my implementation of **<component>**:

```python
<paste code>
```

Context: it should do **<intended behavior>**, with shapes **<shapes>**.

Please:
1. Tell me whether it's correct. If not, **describe the bug conceptually** and point me to
   the line/region — but **don't fix it for me**.
2. Walk the tensor shapes and flag any silent broadcasting.
3. Check: masking, numerical stability, train/eval mismatch, leakage (as relevant).
4. Ask me **1–2 quiz questions** to confirm I understand.
5. Suggest a **test** that would catch this class of bug.

Then stop and let me attempt the fix.
