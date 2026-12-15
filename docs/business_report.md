# Business report: Olist Brazilian e-commerce, 2016 to 2018

**Scope.** 98,199 orders and R$13.5M of product revenue placed on the Olist marketplace between September 2016 and August 2018 (the Kaggle "Brazilian E-Commerce Public Dataset by Olist"). Revenue means the sum of item prices for orders that were not cancelled or unavailable. Freight is reported separately.

**Reading note.** September 2016, October to December 2016 and September 2018 hold only a handful of orders, so they are left out of growth comparisons. Every figure below comes from the gold tables in this repository and is reproduced by the pipeline and tests.

## Summary

1. The marketplace more than doubled in a year: January to August 2018 revenue was R$7.34M against R$3.08M for the same months of 2017 (+138%).
2. Demand and sellers are concentrated: São Paulo is 38% of revenue and 18% of sellers (539 of 3,053) generate 80% of it.
3. Late delivery is the clearest threat to customer satisfaction. 6.8% of delivered orders arrive late, and those customers rate the experience far lower.
4. Customers rarely come back: only 3.0% of customers bought more than once.
5. Remote north and north-east states wait longest, pay the most for freight and receive the most late orders.

---

## Q1. How is revenue growing, and when is the peak?

| Period | Revenue |
|---|---|
| 2017 (full year) | R$6.11M |
| Jan to Aug 2017 | R$3.08M |
| Jan to Aug 2018 | R$7.34M |
| Best month: Nov 2017 | R$1.00M (7,421 orders) |

- Revenue grew +52% in November 2017 compared with October, the Black Friday month, then fell 26% in December.
- After January 2018 monthly revenue stays between R$0.84M and R$0.99M. The 2018 months are flat rather than still accelerating.

**So what.** Growth came from one step up in 2017 and has since levelled off at around R$0.9M a month. Planning should assume a plateau unless new categories or sellers are added, and should plan stock and delivery capacity for the November peak.

## Q2. Which product categories earn the most?

- 74 categories are sold. The top 5 account for 40% of revenue and the top 10 for 62%.
- Top five: health_beauty R$1.26M, watches_gifts R$1.20M, bed_bath_table R$1.04M, sports_leisure R$0.98M, computers_accessories R$0.90M.
- Average prices differ widely: watches_gifts sells at about R$201 an item while bed_bath_table sells at R$93, so the second wins on volume (11,097 items) and the first on price.

**So what.** Revenue leaders are not volume leaders. Marketing can target high-ticket categories for margin and high-volume categories for traffic and repeat purchase.

## Q3. How reliable is delivery in each state?

- Across 96.5k delivered orders, 6.8% arrive after the promised date (measured on calendar dates).
- Best: SP 95.5% on time with an 8.8-day average delivery. Worst large markets: RJ 87.9%, BA 87.8%, CE 86.2%.
- Worst overall: AL 78.6%, MA 82.6%, SE 84.8%. These states also have 21 to 25 day average deliveries.

**So what.** Delivery promises are probably set too optimistically for remote states. Lengthening the promised date there, or adding carriers, would cut late deliveries without changing real speed.

## Q4. Does late delivery hurt reviews?

| Delivery | Orders | Average review | Reviews of 1 or 2 stars |
|---|---|---|---|
| On time or early | 89,443 | 4.29 | 9.3% |
| Late 1 to 3 days | 1,852 | 3.29 | 32.1% |
| Late 4 to 7 days | 1,748 | 2.10 | 67.6% |
| Late more than 7 days | 2,781 | 1.70 | 79.3% |

- A delay of just one to three days costs a full star. Beyond a week, four in five customers leave a poor review.
- These are associations in observational data. Late orders may also differ in other ways, so the size of the effect is an upper estimate. The direction is not in doubt.

**So what.** Even small delays are expensive, so the priority is preventing late orders, and proactive messages for orders running late.

## Q5. How do customers pay?

- Credit card is 78.5% of payment value (R$12.35M), with 3.5 instalments on average. Boleto is 18.0%, vouchers 2.2% and debit card 1.3%.

**So what.** Checkout must work well with instalments. Credit risk and cash-flow planning follow the card schedule. This also matters for credit-risk work: instalment use is a visible customer behaviour.

## Q6. Do customers come back?

- Of about 95,000 customers, 2,888 (3.0%) bought more than once.
- In the segmentation, repeat buyers spend more per customer (about R$308 against R$93 to R$296 for the one-time groups).

**So what.** Retention is the biggest unused opportunity. Even moving repeat purchase from 3% to 4% would add roughly a thousand returning customers at a higher spend.

## Q7. How dependent is the marketplace on a few sellers?

- 3,053 sellers earned revenue. 539 of them (17.7%) generate 80% of it. The top 10 sellers alone provide 13.2%, and the top 1% provide 25.8%.

**So what.** The base is broad but top-heavy. Losing a few large sellers is a manageable risk, but the most active sellers shape overall delivery quality, so seller scorecards should track on-time rate and reviews.

## Q8. Where is revenue earned, and what does freight cost?

- São Paulo R$5.16M (38.3%), Rio de Janeiro R$1.81M and Minas Gerais R$1.57M. The top three states hold 63% of revenue.
- Freight is 16.6% of item price overall. It rises from 13.8% in SP to 26.3% in MA and 28.5% in RR.

**So what.** Freight of a quarter of the product price discourages orders from remote states, which also have the weakest delivery. These are the same states in Q3.

---

## Predictive findings

**Late-delivery risk model.** A logistic regression trained on orders before June 2018 and tested on later ones ranks orders by risk with ROC-AUC 0.70 and PR-AUC 0.078 (random 0.036). The riskiest 10% of orders are 2.1 times as likely to be late as average, and the risk bands rise from 0.2% late at the bottom to 7.6% at the top. The model is a modest screening tool, not a precise predictor: the best signal is the promised delivery window.

**Customer segments.** K-means on recency, frequency, spend, reviews, lateness and instalments gives six groups. Two are dependable: customers hit by late delivery (6,187, review 2.3) and repeat buyers (2,887). A third finding is notable: 11% of customers are very unhappy (average review 1.6) although their delivery was not late, so something other than lateness is driving dissatisfaction (product quality or mismatch is the likely candidate). The groups overlap, so they are a guide for analysis, not hard categories.

## Recommended actions

1. Reset promised delivery dates in the slowest states and monitor on-time rate by state.
2. Alert customers early when an order is running late.
3. Investigate the unhappy-but-on-time group by category and seller.
4. Launch a retention programme targeted at second purchases.
5. Add seller scorecards and plan capacity for the November peak.
