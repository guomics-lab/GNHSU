args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Expected input and output CSV paths")

input <- read.csv(args[1], stringsAsFactors = FALSE)
groups <- split(input, list(input$accession, input$cohort), drop = TRUE)
curves <- lapply(groups, function(data) {
  data <- data[complete.cases(data[, c("age", "abundance")]), ]
  fit <- loess(abundance ~ age, data = data, span = 0.75)
  age <- seq(min(data$age), max(data$age), length.out = 80L)
  estimates <- predict(fit, newdata = data.frame(age = age), se = TRUE)
  half_width <- qt(0.975, estimates$df) * estimates$se.fit
  data.frame(
    accession = data$accession[1], cohort = data$cohort[1], age = age,
    fitted = estimates$fit, lower = estimates$fit - half_width,
    upper = estimates$fit + half_width
  )
})
write.csv(do.call(rbind, curves), args[2], row.names = FALSE)
