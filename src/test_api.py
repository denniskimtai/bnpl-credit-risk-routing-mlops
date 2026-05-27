from api import BNPLApplication, ModelPackage, app, resolve_package_dir


def main() -> None:
    package = ModelPackage(resolve_package_dir())
    applications = [
        BNPLApplication(
            age=32,
            employment_type="Salaried",
            monthly_income=45000.0,
            credit_score=640,
            purchase_amount=1500.0,
            product_category="Electronics",
            bnpl_installments=6,
            app_usage_frequency=7.5,
            location="USA",
            debt_to_income_ratio=0.12,
            risk_score=145.0,
            customer_segment="Medium Risk",
        ),
        BNPLApplication(
            age=22,
            employment_type="Student",
            monthly_income=6000.0,
            credit_score=310,
            purchase_amount=4500.0,
            product_category="Electronics",
            bnpl_installments=12,
            app_usage_frequency=2.0,
            location="USA",
            debt_to_income_ratio=0.75,
            risk_score=360.0,
            customer_segment="High Risk",
        ),
    ]

    result = package.predict(applications)
    print("App title:", app.title)
    print("Package:", package.manifest)
    print("Predict:", result)

    if result.get("prediction_count") != 2:
        raise SystemExit("Expected two predictions")
    if any("decision_band" not in prediction for prediction in result["predictions"]):
        raise SystemExit("Each prediction must include a decision band")


if __name__ == "__main__":
    main()
