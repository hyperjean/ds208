"""Small hand-made transactions used by every test. No production CSV is needed."""
import numpy as np
import pandas as pd

COLUMNS = [
    "Transaction ID", "Customer ID", "Category", "Item", "Price Per Unit", "Quantity",
    "Total Spent", "Payment Method", "Location", "Transaction Date", "Discount Applied",
]
NAN = np.nan


def make_raw() -> pd.DataFrame:
    """Eleven raw rows that exercise every cleaning rule.

    r1  complete                                 -> kept, Discount Yes
    r2  Price and Item missing                   -> Price = 40/5 = 8.0, Item recovered from r1
    r3  Quantity missing                         -> Quantity = 82.5/27.5 = 3
    r4  Total missing                            -> Total = 27.5 * 4 = 110
    r5  Price, Quantity and Item missing (2 gaps)-> dropped (not derivable)
    r6  Price, Quantity, Total missing           -> dropped
    r7  Price missing, Quantity = 0, Total = 0   -> dropped (zero quantity cannot give a price)
    r8  complete with Quantity = 0               -> kept (0 x 21.5 = 0)
    r9  every text field padded with spaces      -> stripped, " TRUE " -> Yes
    r10 malformed ids, discount "maybe"          -> kept, reported as malformed, Unknown
    r11 duplicate of r1 (padded id)              -> removed after stripping
    """
    rows = [
        ("TXN_1000001", "CUST_01", "Food", "Item_3_FOOD", 8.0, 2.0, 16.0, "Cash", "Online", "2023-01-05", True),
        ("TXN_1000002", "CUST_02", "Food", None, NAN, 5.0, 40.0, "Digital Wallet", "In-store", "2023-02-10", False),
        ("TXN_1000003", "CUST_03", "Beverages", "Item_16_BEV", 27.5, NAN, 82.5, "Credit Card", "Online", "2023-03-15", None),
        ("TXN_1000004", "CUST_04", "Beverages", "Item_16_BEV", 27.5, 4.0, NAN, "Cash", "Online", "2023-03-20", True),
        ("TXN_1000005", "CUST_05", "Butchers", None, NAN, NAN, 30.0, "Cash", "Online", "2023-05-01", False),
        ("TXN_1000006", "CUST_06", "Butchers", "Item_12_BUT", NAN, NAN, NAN, "Cash", "Online", "2023-05-02", False),
        ("TXN_1000007", "CUST_07", "Butchers", "Item_12_BUT", NAN, 0.0, 0.0, "Cash", "Online", "2023-05-03", False),
        ("TXN_1000008", "CUST_08", "Butchers", "Item_12_BUT", 21.5, 0.0, 0.0, "Cash", "Online", "2023-05-04", False),
        (" TXN_1000009 ", "CUST_09 ", "  Patisserie ", "Item_10_PAT ", 18.5, 1.0, 18.5, " Cash", "Online ", "2023-04-01", " TRUE "),
        ("TX_12", "CUST_1", "Food", "bad_item", 5.0, 1.0, 5.0, "Cash", "Online", "2023-06-01", "maybe"),
        (" TXN_1000001 ", "CUST_01", "Food", "Item_3_FOOD", 8.0, 2.0, 16.0, "Cash", "Online", "2023-01-05", True),
    ]
    return pd.DataFrame(rows, columns=COLUMNS)
