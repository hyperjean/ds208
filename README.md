# ds208
Retail Store Sales Analysis Pipeline.

## Structure
- `src/pipeline.py`: Implements deterministic regex validation, data type coercion, price/quantity back-calculations, and database item recoveries.
- `tests/`: Automated unit tests checking standard cleanup functions.
- `notebooks/`: Exploratory Data Analysis notebooks.

## Running Tests
To run the pipeline test suite:
```bash
python -m unittest discover -s tests
```
