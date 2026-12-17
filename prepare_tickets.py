import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Load existing dataset
df = pd.read_csv(DATA_DIR / "tickets_raw.csv")
# Remove records with missing text or category
df["text"] = df["text"].fillna("").astype(str).str.strip()
df["category"] = df["category"].fillna("").astype(str).str.strip()

df = df[
    (df["text"] != "") &
    (df["category"] != "")
].copy()

# Priority assignment for existing tickets
def assign_priority(text):
    text = str(text).lower()

    if any(word in text for word in [
        "urgent", "fraud", "hacked", "blocked"
    ]):
        return "High"

    elif any(word in text for word in [
        "failed", "error", "incorrect", "deducted"
    ]):
        return "Medium"

    return "Low"


df["priority"] = df["text"].apply(assign_priority)

# Ticket templates
templates = {
    "Billing": [
        "Incorrect amount charged on my bill",
        "Refund has not been received",
        "Extra charges added to invoice",
        "Unable to access billing statement",
        "Payment deducted twice"
    ],

    "Technical": [
        "Application is not opening",
        "Website shows an error",
        "Unable to login",
        "Mobile application keeps crashing",
        "Page is loading very slowly"
    ],

    "Account": [
        "Unable to update my profile",
        "Please help reset my password",
        "Account has been locked",
        "Unable to verify my account",
        "My account details are incorrect"
    ],

    "Payment": [
        "Payment transaction failed",
        "Money deducted but order not confirmed",
        "Payment is still pending",
        "Unable to complete online payment",
        "Transaction failed but amount deducted"
    ],

    "Delivery": [
        "My order has not been delivered",
        "Delivery is delayed",
        "Wrong product received",
        "Package arrived damaged",
        "Unable to track my order"
    ]
}

# Generate additional tickets
new_tickets = []

priority_levels = {
    "High": "URGENT attention required",
    "Medium": "Please resolve this issue",
    "Low": "Request for normal assistance"
}

ticket_id = 1

for category, messages in templates.items():

    for priority, description in priority_levels.items():

        for i in range(40):

            message = messages[i % len(messages)]

            new_tickets.append({
                "ticket_id": f"NEW_{ticket_id}",
                "text": f"{description}: {message}. Reference number {ticket_id}",
                "category": category,
                "priority": priority
            })

            # Convert new tickets into DataFrame
new_df = pd.DataFrame(new_tickets)

# Combine existing and new tickets
final_df = pd.concat(
    [df, new_df],
    ignore_index=True
)

# Clean text
final_df["text"] = (
    final_df["text"]
    .astype(str)
    .str.lower()
    .str.strip()
)

# Remove duplicates
final_df = final_df.drop_duplicates(
    subset=["text"]
)

# Save cleaned dataset
final_df.to_csv(
    DATA_DIR / "tickets_clean.csv",
    index=False
)

# Display results
print("\nDATASET PREPARATION COMPLETED")
print("Total Tickets:", len(final_df))

print("\nCategory Balance:")
print(final_df["category"].value_counts())

print("\nPriority Balance:")
print(final_df["priority"].value_counts())

print("\nDataset saved successfully!")