# Superset Churn Marketing Dashboard

SQLite connection URI:

`sqlite:////Users/masya/model/generated/superset/churn_marketing_dashboard.sqlite`

Recommended dashboard charts:

1. KPI cards from `user_churn_mart`: users, actual_churn_rate, avg business_risk_score, revenue_at_risk.
2. Bar chart from `segment_metrics`: revenue_at_risk by subscription_plan / primary_device / risk_band.
3. Heatmap from `segment_metrics`: actual_churn_rate by segment_type and segment_value.
4. Bar chart from `behavior_insights`: delta_churned_minus_active by metric.
5. Model leaderboard from `model_comparison`: AUC/AP/F1 by model_name.
6. Recommendation performance from `recommendation_performance`: CTR by recommendation_type and risk_band.
7. Content performance from `content_performance`: completion_rate and exposed_churn_rate by genre.
8. Action table from `retention_playbook`: risk_driver -> campaign -> KPI.

Note: `business_risk_score` is an interpretable product proxy for dashboarding.
For production, replace it with saved model probabilities from the churn pipeline.
