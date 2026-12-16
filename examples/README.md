# Examples

Templates only: the paths are placeholders. Replace them with your own files and the
outcomes you expect.

- `tasks.example.jsonl`: tasks for `asmgate bench agent`. One JSON object per line with `id`,
  `prompt` (what you would type) and `expect` (any of `decision`, `annotated`, `st`).
- `manifest.example.tsv`: samples for `asmgate batch`. Tab-separated; `species` and `expect`
  may be left empty.

To make read sets with a known problem, see `asmgate simulate --help`.
