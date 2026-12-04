"""Generate the fictional bank's policy documents as multi-page PDFs (pip install reportlab).
The brief says teams must NOT share a fixed document set - edit the text/numbers below to make them yours,
re-run, then update eval/eval_set.csv expected answers.

  python scripts/make_sample_docs.py
"""
import os

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANK = "Kaveri Retail Bank (fictional)"

DOCS = {
    "sample-docs/savings-account-terms.pdf": ("Savings Account Terms and Conditions", [
        [("1. Eligibility", "Any resident individual aged 18 or above can open a savings account after completing KYC. "
          "Minors aged 10 to 17 may open a Junior Savings account operated jointly with a parent or guardian."),
         ("2. Minimum balance", "Customers must maintain a minimum average monthly balance (AMB) of INR 10,000 in metro and urban branches, "
          "INR 5,000 in semi-urban branches and INR 2,500 in rural branches. Salary accounts and Basic Savings Bank Deposit accounts have no minimum balance requirement."),
         ("3. Charges for non-maintenance", "If the AMB falls below the required level, a charge of 6% of the shortfall, capped at INR 500 plus GST per month, is applied. "
          "The bank will send an SMS and email alert before levying the charge.")],
        [("4. Interest", "Interest is calculated on the daily closing balance. The rate is 3.00% per annum on balances up to INR 10 lakh and 3.50% per annum on the portion above INR 10 lakh. "
          "Interest is credited quarterly, in March, June, September and December."),
         ("5. Dormant accounts", "An account with no customer-induced transaction for 24 months is classified as dormant (inoperative). "
          "It can be reactivated by submitting updated KYC documents at any branch or through video KYC. No charge is levied for reactivation."),
         ("6. Account closure", "Closing an account within 14 days of opening is free. Closure between 15 days and 12 months attracts a fee of INR 500 plus GST. "
          "Closure after 12 months is free. The remaining balance is paid by transfer to another account in the customer's name or by demand draft.")],
    ]),
    "sample-docs/fees-and-charges-schedule.pdf": ("Schedule of Fees and Charges", [
        [("1. Debit card fees", "Classic debit card annual fee: INR 250 plus GST. Platinum debit card annual fee: INR 650 plus GST. Card replacement: INR 200 plus GST."),
         ("2. Overseas card transactions", "A foreign currency markup of 3.5% of the transaction value plus GST applies to all international purchases and ATM withdrawals made with a debit or credit card. "
          "International ATM cash withdrawal also carries a fee of INR 150 per withdrawal plus GST."),
         ("3. ATM usage", "Five free transactions per month at the bank's own ATMs. At other banks' ATMs, three free transactions per month in metro locations and five in non-metro locations. "
          "Each transaction beyond the free limit costs INR 21 plus GST.")],
        [("4. Fund transfers", "NEFT and RTGS through internet or mobile banking are free. NEFT at a branch: INR 2.50 for up to INR 10,000 and INR 25 above INR 2 lakh. "
          "IMPS: free up to INR 1,000; INR 5 plus GST for INR 1,001 to INR 1 lakh; INR 15 plus GST above INR 1 lakh. UPI transfers are free."),
         ("5. Cheques", "Cheque book: first 25 leaves per year free, then INR 4 per leaf. Cheque return (bounce) for insufficient funds: INR 500 per instance. Stop payment: INR 100 per cheque."),
         ("6. Other services", "Duplicate physical statement: INR 100 per statement. SMS alerts: INR 15 per quarter. Balance certificate: INR 100. Demand draft: INR 3 per INR 1,000, minimum INR 50.")],
    ]),
    "sample-docs/loan-eligibility-policy.pdf": ("Personal Loan Eligibility Policy", [
        [("1. Who can apply", "Salaried applicants aged 21 to 60 years with a minimum net monthly income of INR 25,000. "
          "Self-employed applicants aged 25 to 65 years with a minimum annual income of INR 4 lakh shown in income tax returns for the last two years."),
         ("2. Employment and credit", "Salaried applicants need at least 2 years of total work experience and 1 year with the current employer. "
          "A credit (CIBIL) score of 700 or above is required. Total EMIs including the new loan must not exceed 50% of net monthly income (FOIR)."),
         ("3. Loan amount and tenure", "Loan amount: INR 50,000 to INR 25 lakh. Tenure: 12 to 60 months. The interest rate ranges from 10.50% to 18.00% per annum depending on credit profile.")],
        [("4. Documents required", "Salaried: PAN card; Aadhaar or another address proof; salary slips for the last 3 months; bank statements for the last 6 months; Form 16 for the latest year. "
          "Self-employed: PAN card; address proof; income tax returns for 2 years; business proof; bank statements for the last 12 months."),
         ("5. Fees", "Processing fee: 1.5% of the loan amount, maximum INR 10,000, plus GST. Late EMI payment: 2% per month on the overdue amount."),
         ("6. Prepayment", "Part-prepayment or foreclosure is allowed after 12 EMIs have been paid, with a charge of 3% of the principal outstanding. "
          "No prepayment charge applies to floating-rate loans taken by individuals.")],
    ]),
    "sample-docs/card-dispute-procedure.pdf": ("Card Transaction Dispute Procedure", [
        [("1. Raising a dispute", "Customers must raise a dispute within 30 days of the statement date on which the transaction appears. "
          "Disputes can be raised in the mobile app (Cards > Dispute), at any branch, or by calling the 24x7 helpline 1800-000-0000."),
         ("2. Unauthorised transactions", "If you suspect fraud, block your card immediately through the app or helpline. "
          "If an unauthorised electronic transaction is reported within 3 working days, the customer's liability is zero. "
          "If reported within 4 to 7 working days, liability is limited to INR 10,000 for savings accounts and INR 25,000 for credit cards. "
          "After 7 working days, liability is decided as per the bank's board-approved policy.")],
        [("3. Investigation and timelines", "The bank acknowledges the dispute within 2 working days. For eligible disputes, a provisional (shadow) credit is given within 10 working days. "
          "Domestic disputes are resolved within 45 days and international disputes within 90 days, through the card network's chargeback process."),
         ("4. Documents", "Customers may be asked for a signed dispute form, a copy of the merchant communication and, for fraud cases, a police complaint copy."),
         ("5. Outcome", "If the dispute is accepted, the provisional credit becomes permanent. If it is rejected, the provisional credit is reversed after 5 working days' notice with the reason.")],
    ]),
    "sample-docs/privacy-policy.pdf": ("Customer Privacy Policy", [
        [("1. Information we collect", "Identity and KYC details, contact details, account and transaction data, device and app usage data, and call recordings for quality and training."),
         ("2. How we use it", "To provide banking services, prevent fraud, meet legal and regulatory obligations, and, with consent, to send offers. "
          "The bank does not sell customer data to third parties."),
         ("3. Sharing", "Data is shared only with regulators, credit information companies, payment networks and service providers bound by confidentiality agreements.")],
        [("4. Retention", "Account records are retained for 8 years after the account is closed, or longer where required by law."),
         ("5. AI assistant", "Questions sent to the bank's AI assistant are masked to remove card numbers, ID numbers, phone numbers and email addresses before processing and logging. "
          "The AI assistant cannot see other customers' data."),
         ("6. Your rights and grievances", "Customers can request access to or correction of their data and withdraw marketing consent at any time. "
          "Contact the Grievance Officer at privacy@kaveribank.example. Complaints are answered within 30 days.")],
    ]),
    # Not in sample-docs/: upload this one LIVE during the demo (step 13) to show new-document ingestion.
    "sample-docs/demo-upload/fixed-deposit-premature-withdrawal-policy.pdf": ("Fixed Deposit Premature Withdrawal Policy", [
        [("1. Fixed deposit basics", "Minimum deposit: INR 5,000. Tenure: 7 days to 10 years. Senior citizens (60 years and above) receive an additional 0.50% interest per annum."),
         ("2. Premature withdrawal penalty", "A penalty of 1.00% is deducted from the interest rate applicable for the period the deposit actually stayed with the bank. "
          "No penalty applies if the deposit is withdrawn within 7 days of opening, but no interest is paid in that case.")],
        [("3. Partial withdrawal", "Partial premature withdrawal is allowed in multiples of INR 1,000; the remaining amount continues at the original rate."),
         ("4. Loan against FD", "Instead of breaking the deposit, customers can take an overdraft of up to 90% of the deposit value at 1.00% above the FD rate.")],
    ]),
}


def build(path, title, pages):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    styles = getSampleStyleSheet()
    story = []
    for i, sections in enumerate(pages):
        story += [Paragraph(f"{BANK} - {title}", styles["Title"] if i == 0 else styles["Heading2"]),
                  Paragraph("Version 2026.1 - effective 01 April 2026", styles["Italic"]), Spacer(1, 10)]
        for heading, body in sections:
            story += [Paragraph(heading, styles["Heading3"]), Paragraph(body, styles["BodyText"]), Spacer(1, 6)]
        if i < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(path, pagesize=A4, title=title, author=BANK).build(story)


if __name__ == "__main__":
    for rel, (title, pages) in DOCS.items():
        build(os.path.join(ROOT, rel), title, pages)
        print("wrote", rel)
