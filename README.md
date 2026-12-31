# monteloanco
Probabilistic Credit Risk Management Framework

Each loan is represented by a transition matrix instead of a credit score, so it can be simulated month by month to give payments and profit in dollars, with a range.

The notebooks tell the story in order:

1. `01_data`: what one snapshot of 2.26 million Lending Club loans can tell us
2. `02_loan_as_matrix`: why use a matrix instead of a score
3. `03_learning_from_outcomes`: how six facts about a loan can train one, and reveal past arrears
4. `04_train`: training, and what the model learned
5. `05_validate`: does it predict loans it has never seen, and where does it fail?
6. `06_score_applications`: ranking and pricing new applications
7. `07_forecast_portfolio`: what the existing book is worth, and what a recession would do

See [AGENTS.md](AGENTS.md) for the goals, layout and commands.
