# 2.2. Выбор архитектуры модели для прогнозирования оттока: источники и логика раздела

## Общая идея раздела

Раздел 2.2 должен обосновать, почему в работе рассматривается несколько кандидатных архитектур: градиентный бустинг, полносвязные нейронные сети, рекуррентные модели, Transformer и гибридные подходы. В теоретической части не следует утверждать, какая архитектура является лучшей: это должно быть установлено в проектной части на основе экспериментов. Поэтому акцент раздела должен быть смещен на постановку архитектурных гипотез и объяснение того, какие типы данных способна обрабатывать каждая группа моделей. Логика раздела должна идти от природы данных к набору архитектур для последующего сравнения:

1. Данные онлайн-кинотеатра имеют смешанную структуру: есть табличные признаки пользователя и последовательности событий.
2. Для табличных признаков сильными базовыми моделями являются алгоритмы градиентного бустинга.
3. Для последовательностей событий нужны модели, способные учитывать порядок действий пользователя.
4. LSTM/BiLSTM позволяют анализировать последовательности и учитывать порядок действий пользователя.
5. Transformer использует механизм внимания и является альтернативной архитектурой для извлечения значимых паттернов из событийной истории.
6. Гибридные подходы рассматриваются как отдельное направление, поскольку позволяют объединять табличные признаки и представления, полученные из последовательностей.

## Источники по прогнозированию оттока и выбору моделей

1. Imani M., Joudaki M., Beikmohammadi A., Arabnia H. R. Customer Churn Prediction: A Systematic Review of Recent Advances, Trends, and Challenges in Machine Learning and Deep Learning. Machine Learning and Knowledge Extraction, 2025.  
   Ссылка: https://www.mdpi.com/2504-4990/7/3/105  
   Назначение: обзор современных подходов к customer churn prediction, включая ML, DL, интерпретируемость, бизнес-ориентированную оценку и проблемы внедрения. Подходит для вводной части 2.2.

2. Amin A. et al. A comparison of machine learning techniques for customer churn prediction. Journal of Big Data / related Elsevier entry, 2016.  
   Ссылка: https://www.sciencedirect.com/science/article/pii/S1569190X15000386  
   Назначение: сравнительный анализ классических методов машинного обучения в задаче оттока. Можно использовать для обоснования необходимости сравнения нескольких моделей.

3. Vafeiadis T. et al. A comparison of machine learning techniques for customer churn prediction. Simulation Modelling Practice and Theory, 2015.  
   Ссылка: https://www.sciencedirect.com/science/article/pii/S1569190X15000386  
   Назначение: прикладное сравнение алгоритмов ML для churn prediction, включая деревья решений, нейронные сети и SVM.

4. De Caigny A., Coussement K., De Bock K. W. A new hybrid classification algorithm for customer churn prediction based on logistic regression and decision trees. European Journal of Operational Research, 2018.  
   Ссылка: https://www.sciencedirect.com/science/article/pii/S0377221718301243  
   Назначение: обоснование гибридных моделей для customer churn prediction и необходимости баланса между качеством прогноза и интерпретируемостью.

5. Mena G., Coussement K., De Bock K. W. et al. Exploiting time-varying RFM measures for customer churn prediction with deep neural networks. Annals of Operations Research, 2024.  
   Ссылка: https://link.springer.com/article/10.1007/s10479-023-05259-9  
   Назначение: один из ключевых источников для нашей работы. В статье рассматриваются временно изменяющиеся признаки, рекуррентные сети, Transformer и смешанные наборы признаков в customer churn prediction. Источник подходит для обоснования необходимости сравнения последовательных и гибридных архитектур.

6. Churn Prediction with Sequential Data and Deep Neural Networks. A Comparative Analysis. arXiv, 2019.  
   Ссылка: https://arxiv.org/abs/1909.11114  
   Назначение: источник для обоснования того, что стандартные табличные модели не используют последовательную структуру данных без предварительной агрегации, а LSTM может извлекать сигнал из временных признаков.

7. A High-Performance Customer Churn Prediction System based on Self-Attention. arXiv, 2022.  
   Ссылка: https://arxiv.org/abs/2206.01523  
   Назначение: источник для обоснования self-attention в churn prediction и использования attention-механизма как одной из кандидатных архитектур.

8. Khattak A. et al. Customer churn prediction using composite deep learning technique. Scientific Reports, 2023.  
   Ссылка: https://www.nature.com/articles/s41598-023-44396-w  
   Назначение: пример применения глубокого обучения и комбинированных архитектур в задаче оттока. Полезен для раздела о гибридных подходах.

## Источники по градиентному бустингу

9. Friedman J. H. Greedy Function Approximation: A Gradient Boosting Machine. Annals of Statistics, 2001.  
   Ссылка: https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full  
   Назначение: фундаментальный источник по градиентному бустингу. Нужен для теоретического обоснования класса моделей boosting.

10. Chen T., Guestrin C. XGBoost: A Scalable Tree Boosting System. KDD, 2016.  
    Ссылка: https://arxiv.org/abs/1603.02754  
    PDF: https://arxiv.org/pdf/1603.02754  
    Назначение: масштабируемая реализация градиентного бустинга над деревьями решений. Можно использовать для объяснения, почему бустинги являются сильными baseline-моделями.

11. Ke G. et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS, 2017.  
    Ссылка: https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree  
    PDF: https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree.pdf  
    Назначение: основной источник по LightGBM. Важно для обоснования включения LightGBM в набор кандидатных моделей для табличных признаков высокой размерности.

12. Prokhorenkova L. et al. CatBoost: unbiased boosting with categorical features. NeurIPS, 2018.  
    Ссылка: https://papers.neurips.cc/paper/7898-catboost-unbiased-boosting-with-categorical-features  
    PDF: https://papers.nips.cc/paper/7898-catboost-unbiased-boosting-with-categorical-features.pdf  
    arXiv: https://arxiv.org/abs/1706.09516  
    Назначение: основной источник по CatBoost. Нужен для объяснения обработки категориальных признаков и ordered boosting.

## Источники по нейросетевым архитектурам

13. Hornik K., Stinchcombe M., White H. Multilayer feedforward networks are universal approximators. Neural Networks, 1989.  
    Ссылка: https://www.sciencedirect.com/science/article/pii/0893608089900208/pdf  
    Дополнительная карточка: https://www.cs.utexas.edu/~shivaram/readings/b2hd-HornikSW1989.html  
    Назначение: теоретическое обоснование MLP как универсального аппроксиматора нелинейных зависимостей.

14. Goodfellow I., Bengio Y., Courville A. Deep Learning. MIT Press, 2016.  
    Ссылка: https://www.deeplearningbook.org/  
    Страница MIT Press: https://mitpress.mit.edu/9780262035613/deep-learning/  
    Назначение: базовый источник по нейронным сетям, функциям активации, обучению представлений, регуляризации и sequence modeling.

15. Hochreiter S., Schmidhuber J. Long Short-Term Memory. Neural Computation, 1997.  
    Ссылка: https://direct.mit.edu/neco/article-abstract/9/8/1735/6109/Long-Short-Term-Memory  
    DOI: https://doi.org/10.1162/neco.1997.9.8.1735  
    Назначение: фундаментальный источник по LSTM. Нужен для объяснения обработки последовательностей и проблемы долгосрочных зависимостей.

16. Ioffe S., Szegedy C. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. ICML, 2015.  
    Ссылка: https://research.google/pubs/batch-normalization-accelerating-deep-network-training-by-reducing-internal-covariate-shift/  
    arXiv: https://arxiv.org/abs/1502.03167  
    Назначение: источник для обоснования нормализации в MLP и стабилизации обучения глубоких моделей.

17. Loshchilov I., Hutter F. Decoupled Weight Decay Regularization. ICLR, 2019.  
    Ссылка: https://arxiv.org/abs/1711.05101  
    Назначение: источник для AdamW и weight decay, если в разделе потребуется объяснять регуляризацию и оптимизацию нейросетей.

## Источники по Transformer и attention

18. Vaswani A. et al. Attention Is All You Need. NeurIPS, 2017.  
    Ссылка: https://papers.neurips.cc/paper/7181-attention-is-all-you-need  
    PDF: https://papers.neurips.cc/paper/7181-attention-is-all-you-need.pdf  
    arXiv: https://arxiv.org/abs/1706.03762  
    Назначение: фундаментальный источник по Transformer и self-attention. В разделе 2.2 нужен для обоснования использования Transformer для последовательности событий.

19. Bahdanau D., Cho K., Bengio Y. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR, 2015.  
    Ссылка: https://arxiv.org/abs/1409.0473  
    Назначение: источник по механизму attention до Transformer. Можно использовать для краткого объяснения идеи внимания.

20. Mena G. et al. Exploiting time-varying RFM measures for customer churn prediction with deep neural networks. Annals of Operations Research, 2024.  
    Ссылка: https://link.springer.com/article/10.1007/s10479-023-05259-9  
    Назначение: практическое применение RNN и Transformer именно к customer churn prediction. Этот источник стоит использовать повторно в подразделе про последовательные и гибридные архитектуры.

## Источники по интерпретируемости и бизнес-применимости моделей

21. Lundberg S. M., Lee S.-I. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.  
    Ссылка: https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions  
    arXiv: https://arxiv.org/abs/1705.07874  
    Назначение: SHAP. Можно использовать, если в 2.2 или позднее нужно обосновать интерпретацию факторов риска.

22. Molnar C. Interpretable Machine Learning. Online Book.  
    Ссылка: https://christophm.github.io/interpretable-ml-book/  
    Назначение: понятный источник по интерпретации моделей. Полезен для обоснования аналитических витрин и объяснения факторов оттока.

## Русскоязычные источники

23. Применение машинного обучения для прогнозирования оттока клиентов в CRM-системах. КиберЛенинка.  
    Ссылка: https://cyberleninka.ru/article/n/primenenie-mashinnogo-obucheniya-dlya-prognozirovaniya-ottoka-klientov-v-crm-sistemah  
    Назначение: русскоязычный источник для прикладного обоснования churn prediction в CRM и клиентской аналитике.

24. Клиентская аналитика и прогнозирование оттока клиентов с использованием машинного обучения. КиберЛенинка / eLIBRARY-подобные публикации можно дополнительно подобрать под требования кафедры.  
    Поисковая ссылка: https://cyberleninka.ru/search?q=%D0%BF%D1%80%D0%BE%D0%B3%D0%BD%D0%BE%D0%B7%D0%B8%D1%80%D0%BE%D0%B2%D0%B0%D0%BD%D0%B8%D0%B5%20%D0%BE%D1%82%D1%82%D0%BE%D0%BA%D0%B0%20%D0%BA%D0%BB%D0%B8%D0%B5%D0%BD%D1%82%D0%BE%D0%B2%20%D0%BC%D0%B0%D1%88%D0%B8%D0%BD%D0%BD%D0%BE%D0%B5%20%D0%BE%D0%B1%D1%83%D1%87%D0%B5%D0%BD%D0%B8%D0%B5  
    Назначение: можно выбрать 1–2 русскоязычные статьи для усиления отечественного блока источников.

## Как распределить источники по тексту раздела 2.2

В начале раздела следует сослаться на систематический обзор customer churn prediction [1], чтобы показать, что задача решается широким набором методов ML и DL. Для обоснования бустингов использовать Friedman [9], XGBoost [10], LightGBM [11] и CatBoost [12]. Для MLP использовать Hornik et al. [13] и Goodfellow et al. [14]. Для BiLSTM использовать Hochreiter и Schmidhuber [15]. Для Transformer использовать Vaswani et al. [18] и Bahdanau et al. [19]. Для прямой связи с churn prediction на последовательных данных использовать Mena et al. [5, 20], а также работу про churn prediction with sequential data [6]. Для гибридных подходов использовать De Caigny et al. [4], Mena et al. [5] и общий тезис о необходимости объединения статических, агрегированных и временных признаков. При этом в теоретической части важно формулировать гибридную архитектуру как исследуемую гипотезу, а не как заранее выбранную лучшую модель.

## Предлагаемая структура раздела 2.2

2.2.1. Особенности данных и требования к архитектуре модели  
Здесь описать, что данные состоят из табличных признаков и последовательностей событий. Поэтому одной модели может быть недостаточно для полного использования информации.

2.2.2. Модели градиентного бустинга для табличных признаков  
Описать Gradient Boosting, XGBoost, LightGBM, CatBoost. Объяснить, что эти модели рассматриваются как кандидаты для обработки табличных и агрегированных признаков.

2.2.3. Полносвязные нейронные сети для табличных данных  
Описать MLP, embedding категориальных признаков, BatchNorm/Dropout при необходимости. Указать, что MLP служит нейросетевой альтернативой табличным алгоритмам и может быть включена в гибридные архитектуры.

2.2.4. Рекуррентные модели для последовательностей пользовательских событий  
Описать LSTM/BiLSTM и их применимость к последовательности действий пользователя. Не утверждать, что они лучше или хуже Transformer, а обозначить их как один из подходов к анализу временной структуры.

2.2.5. Transformer и механизм внимания для анализа событийной истории  
Описать self-attention и его потенциальную пользу: модель может учитывать связи между событиями в истории пользователя и выделять значимые действия.

2.2.6. Гибридные архитектуры для объединения табличных и последовательных признаков  
Описать несколько возможных вариантов гибридизации: MLP + LSTM, MLP + Transformer, а также подход, при котором последовательная модель формирует embedding \(z_i\), а итоговый классификатор обучается на объединении \(x_i^{tab}\) и \(z_i\). Указать, что выбор конкретной лучшей конфигурации выполняется в проектной части на основе экспериментального сравнения.

## Ключевая формулировка для будущего текста

Выбор архитектуры модели в работе определяется структурой данных. Поскольку поведение пользователя онлайн-кинотеатра описывается как совокупностью табличных признаков, так и последовательностью событий, целесообразно рассмотреть три группы кандидатных решений: модели для табличных данных, модели для последовательностей и гибридные архитектуры. Такой подход позволяет в проектной части экспериментально оценить вклад агрегированных признаков, временной динамики поведения и их совместного использования в задаче прогнозирования оттока.
