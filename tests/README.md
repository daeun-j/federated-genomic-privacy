# Tests

Run `python -m pytest tests -q -rs` after the documented installation.
Fixtures use generated people, arrays and small neural networks; none are
biological evidence. `fixture_native_adapter.py` provides an embedding/prediction
head so all ten methods execute their actual local-training paths on CPU.

The tests check donor identity, role integrity, native masks, source hashes,
model-specific settings, shadow-only selection, finite noise accounting,
exact-order streaming, empirical low-FPR thresholds and donor-level frontier
uncertainty. `test_public_workflow.py` checks the full-parameter public interface with the
default 50-round, batch-4 protocol and config-driven overrides: twenty jobs by default, or one target/shadow
pair per condition selected with `init --defenses`. It also checks saved CLI
choices, immutable selection, selective development/training and reports that
complete using only the selected conditions.
