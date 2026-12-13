# Voice Studio Math Creator

## Humans

```bash
./lab start      # API in background → http://127.0.0.1:8787
./lab start --fg # foreground (Ctrl-C)
./lab open       # interactive atelier at /studio
./lab doctor
```

`/studio` ritual: journeys (⌥/double-click to run) · vault search (`/`) · replay · export seals/taste.

## Agents

1. `math_studio` / `GET /api/math/studio` / `/studio`
2. `math_journey` / `math_journeys` — curated one-shot or batch seal
3. Discover → certificate → verify → preference duel
4. Vault: `GET /api/math/certificates?q=` · `math_certificate_export` · `math_certificate_replay`
5. Exports: `preferences.jsonl`, `underkeel_prefs.jsonl`, `certificates.jsonl`

**1.8.0** — background `./lab start`, one-click/⌥ journey run, batch `math_journeys`, taste export.
