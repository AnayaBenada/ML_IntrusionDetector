# Dataset Exploration Comments

## Potential Data-Leakage Columns

The following keyword list identifies column names that may contain address, port, time, or date information:

```python
keywords = ['ADDR', 'PORT', 'TIME', 'MILLISECONDS', 'DATE']
```

The list is created because these column names may represent information that should not be used when training a machine-learning model. Address, port, timestamp, and date fields can sometimes reflect dataset-specific details or give the model information that would not be available in a realistic prediction scenario.

```python
possible_cheat_cols = [
    col for col in datafile.columns
    if any(word in col.upper() for word in keywords)
]
```

- `datafile.columns` provides all of the dataset's column names.
- `col.upper()` converts one column name to uppercase so matching is case-insensitive.
- `any(word in col.upper() for word in keywords)` checks whether the column name contains at least one keyword.
- The list comprehension adds a matching column name to `possible_cheat_cols`.

```python
print(f"Possible cheat columns: {possible_cheat_cols}")
print(df.columns)
```

This line displays the identified column names for further review. The results are only a heuristic and do not prove that a column causes data leakage.
