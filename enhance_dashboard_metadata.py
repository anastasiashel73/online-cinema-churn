import json
import uuid
from pathlib import Path

from superset.app import create_app


def main():
    app = create_app()
    with app.app_context():
        from superset import db
        from superset.models.dashboard import Dashboard
        
        # Get the dashboard
        dashboard = (
            db.session.query(Dashboard)
            .filter(Dashboard.slug == "vkr-churn-production-dashboard")
            .one_or_none()
        )
        
        if dashboard:
            # Add rich metadata with business insights
            dashboard.json_metadata = json.dumps({
                "label_colors": {
                    "high": "#EA4335",
                    "critical": "#B31412", 
                    "medium": "#FBBC04",
                    "low": "#34A853",
                    "Premium": "#1A73E8",
                    "Standard": "#4285F4",
                    "Basic": "#5F6368",
                    "Premium+": "#0F9D58",
                },
                "timed_refresh_immune_slices": [],
                "expanded_slices": {},
                "refresh_frequency": 3600,  # 1 hour
                "default_filters": {
                    "country": ["USA", "Canada"],
                    "risk_band": ["high", "critical"],
                    "time_range": "Last month",
                },
                "native_filter_configuration": [
                    {
                        "id": 1,
                        "name": "Страна",
                        "filterType": "filter_select",
                        "targets": [
                            {
                                "datasetId": 1,
                                "column": {
                                    "name": "country"
                                }
                            }
                        ],
                        "defaultDataMask": {
                            "extraFormData": {
                                "filters": [
                                    {
                                        "col": "country",
                                        "op": "IN",
                                        "val": ["USA", "Canada"]
                                    }
                                ]
                            },
                            "filterState": {
                                "values": ["USA", "Canada"]
                            }
                        },
                        "cascadeParentIds": [],
                        "type": "filter_select"
                    },
                    {
                        "id": 2,
                        "name": "Риск-сегмент",
                        "filterType": "filter_select",
                        "targets": [
                            {
                                "datasetId": 1,
                                "column": {
                                    "name": "risk_band"
                                }
                            }
                        ],
                        "defaultDataMask": {
                            "extraFormData": {
                                "filters": [
                                    {
                                        "col": "risk_band",
                                        "op": "IN",
                                        "val": ["high", "critical"]
                                    }
                                ]
                            },
                            "filterState": {
                                "values": ["high", "critical"]
                            }
                        },
                        "cascadeParentIds": [],
                        "type": "filter_select"
                    },
                    {
                        "id": 3,
                        "name": "Тарифный план",
                        "filterType": "filter_select",
                        "targets": [
                            {
                                "datasetId": 1,
                                "column": {
                                    "name": "subscription_plan"
                                }
                            }
                        ],
                        "defaultDataMask": {
                            "extraFormData": {
                                "filters": [
                                    {
                                        "col": "subscription_plan",
                                        "op": "IN",
                                        "val": ["Premium", "Premium+"]
                                    }
                                ]
                            },
                            "filterState": {
                                "values": ["Premium", "Premium+"]
                            }
                        },
                        "cascadeParentIds": [],
                        "type": "filter_select"
                    },
                    {
                        "id": 4,
                        "name": "Основное устройство",
                        "filterType": "filter_select",
                        "targets": [
                            {
                                "datasetId": 1,
                                "column": {
                                    "name": "primary_device"
                                }
                            }
                        ],
                        "defaultDataMask": {
                            "filterState": {
                                "values": []
                            }
                        },
                        "cascadeParentIds": [],
                        "type": "filter_select"
                    },
                    {
                        "id": 5,
                        "name": "Период",
                        "filterType": "filter_time",
                        "targets": [
                            {
                                "datasetId": 1,
                                "time_range": "Last month"
                            }
                        ],
                        "defaultDataMask": {
                            "time_range": "Last month"
                        },
                        "cascadeParentIds": [],
                        "type": "filter_time"
                    }
                ],
                "annotation_layers": [
                    {
                        "name": "Бизнес-события",
                        "description": "Ключевые маркетинговые и продуктовые события",
                        "json": {
                            "annotationLayers": [
                                {
                                    "name": "Запуск новой рекомендации",
                                    "description": "Внедрение гибридной модели рекомендаций",
                                    "time": "2025-11-01",
                                    "overlayType": "event",
                                    "style": {
                                        "backgroundColor": "#4285F4",
                                        "opacity": 0.7
                                    }
                                },
                                {
                                    "name": "Обновление тарифов",
                                    "description": "Изменение ценовой политики Premium+",
                                    "time": "2025-10-15",
                                    "overlayType": "event",
                                    "style": {
                                        "backgroundColor": "#EA4335",
                                        "opacity": 0.7
                                    }
                                },
                                {
                                    "name": "Запуск ML-модели оттока",
                                    "description": "Внедрение прогнозной модели в прод",
                                    "time": "2025-12-01",
                                    "overlayType": "event",
                                    "style": {
                                        "backgroundColor": "#34A853",
                                        "opacity": 0.7
                                    }
                                }
                            ]
                        }
                    }
                ],
                "dashboard_title": "🚀 Продуктовая аналитика оттока: ML Insights & Business Impact",
                "description": (
                    "<div style='padding: 20px; background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); border-radius: 8px; margin-bottom: 20px;'>"
                    "<h2 style='color: #1A73E8; margin-bottom: 15px;'>🚀 ML Insights & Business Impact Dashboard</h2>"
                    "<p style='font-size: 16px; line-height: 1.6; color: #5F6368;'>"
                    "<strong>Цель дашборда:</strong> Обеспечить маркетинг и продукт данными для принятия решений по удержанию пользователей на основе ML-прогнозов."
                    "</p>"
                    "<div style='display: flex; gap: 20px; margin-top: 15px;'>"
                    "<div style='flex: 1; background: white; padding: 15px; border-radius: 6px; border-left: 4px solid #EA4335;'>"
                    "<h3 style='color: #EA4335; margin-top: 0;'>🎯 Ключевые бизнес-метрики</h3>"
                    "<ul style='margin: 10px 0; padding-left: 20px;'>"
                    "<li><strong>Revenue at Risk:</strong> Выручка под угрозой оттока</li>"
                    "<li><strong>Churn Rate by Segment:</strong> Отток по ключевым сегментам</li>"
                    "<li><strong>ML Model Performance:</strong> Точность прогнозов (AUC, F1)</li>"
                    "</ul>"
                    "</div>"
                    "<div style='flex: 1; background: white; padding: 15px; border-radius: 6px; border-left: 4px solid #34A853;'>"
                    "<h3 style='color: #34A853; margin-top: 0;'>💡 Действия на основе данных</h3>"
                    "<ul style='margin: 10px 0; padding-left: 20px;'>"
                    "<li><strong>Targeted Campaigns:</strong> Персонализированные офферы</li>"
                    "<li><strong>Product Improvements:</strong> Улучшение UX на основе фрустраций</li>"
                    "<li><strong>Content Strategy:</strong> Оптимизация рекомендаций</li>"
                    "</ul>"
                    "</div>"
                    "</div>"
                    "<div style='margin-top: 15px; padding: 10px; background: #E8F0FE; border-radius: 4px;'>"
                    "<strong>🔍 Как использовать:</strong> Используйте фильтры для анализа конкретных сегментов. "
                    "Обращайте внимание на корреляцию между риск-факторами и бизнес-метриками. "
                    "Retention Playbook содержит готовые сценарии удержания с ROI."
                    "</div>"
                    "</div>"
                )
            }, ensure_ascii=False)
            
            db.session.commit()
            print("Dashboard metadata updated successfully!")
            print("Added:")
            print("- 5 native filters (country, risk segment, subscription plan, device, time)")
            print("- Business annotation layer")
            print("- Rich HTML description with business insights")
            print("- Default filters for high-value segments")


if __name__ == "__main__":
    main()