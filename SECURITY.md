# Security and Responsible Use

## Credentials

Never commit credentials. The application reads optional services from environment variables:

- `DATAFORSEO_LOGIN`
- `DATAFORSEO_PASSWORD`
- `DATABASE_URL`

Use `env.example` as a template. Do not put real values in that file or in Streamlit source code.

## Data

Raw public-review API responses may contain identifiers, URLs, timestamps, or reviewer-provided text. Keep them outside Git unless redistribution and privacy conditions have been reviewed. Annotator workbooks and adjudication notes are private research records.

## Model output

The dashboard supports research and management review. It must not be used as an autonomous disciplinary, legal, financial, or safety decision system. `other` remains a broad residual class, and external transfer is uneven.

## Reporting a problem

For an academic submission copy, report security or privacy issues privately to the repository owner rather than placing sensitive details in a public issue.
