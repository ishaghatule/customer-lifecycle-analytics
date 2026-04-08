# Data Directory

This directory stores generated datasets. Files are gitignored.

## Generating Data

```bash
make generate-data
```

This generates `data/dataset.pkl` — a dict with keys `users`, `events`, `orders`.

| Key | Description | Approx. Rows |
|-----|-------------|--------------|
| `users` | User profiles with signup info | ~50,000 |
| `events` | Funnel events with session tracking | ~2,000,000 |
| `orders` | Order transactions | ~500,000 |
