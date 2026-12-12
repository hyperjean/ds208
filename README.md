# ds208
Retail Store Sales Analysis Pipeline.

## Structure
- `src/pipeline.py`: Implements deterministic regex validation, data type coercion, price/quantity back-calculations, and database item recoveries.
- `tests/`: Automated unit tests checking standard cleanup functions.
- `notebooks/`: Exploratory Data Analysis notebooks.


Does category actually change how much customers spend?

Across three years and nearly 12,000 checkouts, category differences are real, just too small to carry a growth plan. Butchers leads at  139.12pertransaction( 208,118 total), while Milk Products trails at  119.04( 180,112 total). That $20 gap is not noise, yet no single department is pulling the business forward.

Discounts tell the same story in both units and revenue. The three groups are almost exact thirds of the business: discounted transactions sold 22,239 units for  524,444,full−pricetransactionssold22,123unitsfor 515,135, and the Unknown group sold 21,914 units for  512,492.Thesmalledgefordiscountedtransactions(0.5 23.58 against  23.29,andspendpertransactionis 130.49 against $129.95, a gap well inside the noise (p = 0.80). If discounts pulled in extra volume, the "Yes" bar would sit clearly above "No" on both charts, and it does not. Shoppers already spend steadily across aisles, so broad promos mostly subsidize trips we had already won, which makes blanket discounting a giveaway.

Caveats:
Revenue here is list-price revenue, because Price × Quantity equals Total even on discounted rows, so the charts cannot show what each discount gave away, and the true cost of the promotion is likely larger than any lift. Totals also mix how many transactions there are with how much each one spends, so the fair test is spend per transaction, which shows no effect. Finally, a third of the discount flags are Unknown, and while that group looks like the other two, we cannot prove it, and none of this tells us whether a discount brought a customer through the door in the first place, only that it did not make them spend more once they were there. My recommendation is to stop broad discounting or run it as a test, giving the promotion to a random half of stores or customers and comparing traffic and net margin against a holdout group, after first asking the data owner for net-of-discount amounts and the missing discount flags.
