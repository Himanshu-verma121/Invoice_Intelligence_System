import  sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler 
import joblib
from pathlib import Path



BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "data" / "inventory.db"   



def load_invoice_data():
    conn = sqlite3.connect(DB_PATH)

    query="""
    WITH purchase_agg AS(
    select
    p.PONumber,
    count(distinct p.Brand) as total_brands,
    sum(p.Quantity) as total_item_quantity,
    sum(p.Dollars) as total_item_dollars,
    round(avg(julianday(p.ReceivingDate) - julianday(p.PODate)),2) as avg_receiving_delay
    from purchases p
    group by p.PONumber
    )
    
    SELECT 
    vi.PONumber,
    vi.Quantity as invoice_quantity,
    vi.Dollars as invoice_dollars,
    vi.Freight,
    (julianday(vi.InvoiceDate) - julianday(vi.PODate)) AS days_po_to_invoice,
    (julianday(vi.PayDate) - julianday(vi.InvoiceDate)) AS days_to_pay,
    pa.total_brands,
    pa.total_item_quantity,
    pa.total_item_dollars,
    pa.avg_receiving_delay
    
    from vendor_invoice vi
    LEFT JOIN purchase_agg pa
    ON vi.PONumber = pa.PONumber
    
    """

    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def create_invoice_risk_label(row):
    # Rule 1 — receiving delay too high
    if row["avg_receiving_delay"] > 10:
        return 1

    # Rule 2 — freight is suspiciously high relative to invoice
    if row["invoice_dollars"] > 0:
        freight_ratio = row["Freight"] / row["invoice_dollars"]
        if freight_ratio > 0.10:  # freight > 10% of invoice = suspicious
            return 1

    # Rule 3 — quantity mismatch between invoice and purchase
    if abs(row["invoice_quantity"] - row["total_item_quantity"]) > 5:
        return 1

    # Rule 4 — invoice dollars way higher than item dollars
    if row["total_item_dollars"] > 0:
        dollar_ratio = row["invoice_dollars"] / row["total_item_dollars"]
        if dollar_ratio > 1.10 or dollar_ratio < 0.90:  # ±10% mismatch
            return 1

    return 0


def apply_labels(df):
    df["flag_invoice"] = df.apply(create_invoice_risk_label, axis=1)
    return df

def split_data(df, features, target):
    X = df[features]
    y = df[target]

    return train_test_split(
    X, y, test_size=0.20, random_state=42
    )

def scale_feature(X_train, X_test, scaler_path):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, scaler_path)
    return X_train_scaled, X_test_scaled
    