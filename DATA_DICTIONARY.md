# Data Dictionary

## Dataset Information

Dataset: Iranian Churn Dataset
Source: UCI Machine Learning Repository
Records: 3150
Original input features: 13
Target variables: 1
Selected input features: 11

## Variables

| Feature | Type | Description | Usage |
|---|---|---|---|
| call_failure | Integer | Number of failed calls | Used |
| complains | Binary | 0 = no complaint, 1 = complaint | Used |
| subscription_length | Integer | Subscription duration in months | Used |
| charge_amount | Ordinal | Encoded charge amount level | Used |
| seconds_of_use | Integer | Total call duration in seconds | Used |
| frequency_of_use | Integer | Total number of calls | Used |
| frequency_of_sms | Integer | Number of text messages | Used |
| distinct_called_numbers | Integer | Number of unique called phone numbers | Used |
| age_group | Ordinal | Age category from 1 to 5 | Excluded |
| tariff_plan | Categorical | 1 = pay as you go, 2 = contractual | Used |
| status | Categorical | 1 = active, 2 = non-active | Excluded |
| age | Integer | Dataset-coded age in years | Used |
| customer_value | Float | Calculated customer value measure | Used |
| churn | Binary | 0 = not churn, 1 = churn | Target |

## Observed Training Ranges

| Feature | Minimum | Maximum |
|---|---:|---:|
| call_failure | 0 | 36 |
| complains | 0 | 1 |
| subscription_length | 3 | 46 |
| charge_amount | 0 | 10 |
| seconds_of_use | 0 | 17090 |
| frequency_of_use | 0 | 255 |
| frequency_of_sms | 0 | 522 |
| distinct_called_numbers | 0 | 97 |
| tariff_plan | 1 | 2 |
| age | 15 | 55 |
| customer_value | 0 | 2165.28 |

These ranges describe the training partition, not
necessarily all possible valid customer values.

## Documentation Notes

The UCI description states that Charge Amount ranges
from 0 to 9. However, the observed training data also
contains the value 10. This discrepancy is documented
without modifying the original data.

The Age variable contains coded age values. These values
should not be interpreted as verified exact customer ages.

Customer Value is a calculated dataset measure. The UCI
summary does not provide its complete calculation formula.
It must not be interpreted as a currency amount.

## Target Definition

The input variables summarize the first nine months
of customer information.

Churn indicates customer status at the end of month 12,
providing a three-month planning gap.

## Excluded Features

Age Group:
Excluded because of redundancy with Age.

Status:
Excluded as a precaution against possible target leakage.
The exclusion does not prove that the variable leaks
future information.

## Preprocessing

Numerical variables:
- Median imputation
- StandardScaler

Categorical variables:
- Most frequent imputation
- OneHotEncoder

The 11 selected inputs become 13 transformed columns.

Preprocessing is fitted using training data only.

## Data Quality

- Missing values: 0
- Exact duplicate rows: 300
- Original rows retained.
- Identical input records grouped during splitting.
- Overlapping training and holdout feature groups: 0

Potential outliers were identified using the IQR method.
They were retained because they may represent valid
customer behavior.

## Citation

Iranian Churn [Dataset]. (2020).
UCI Machine Learning Repository.
https://doi.org/10.24432/C5JW3Z

License: Creative Commons Attribution 4.0 International.

