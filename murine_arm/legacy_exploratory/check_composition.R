cat("Loading Metadata...\n")
wt_meta <- read.delim("GSE188819_WT_metadata.txt.gz", row.names = 1, check.names = FALSE)
cer_meta <- read.delim("GSE188819_CER_metadata.txt.gz", row.names = 1, check.names = FALSE)

wt_meta$Condition <- "WT"
cer_meta$Condition <- "CER"
all_meta <- rbind(wt_meta, cer_meta)

cat("\n========================================================\n")
cat("      IDENTIFIED CELL POPULATIONS (THE TARGETS)         \n")
cat("========================================================\n")
print(unique(all_meta$annotated_clusters))

cat("\n========================================================\n")
cat("      CELLULAR COMPOSITION SHIFT (WT vs CER)            \n")
cat("      (Values are Percentages of Total Organ)           \n")
cat("========================================================\n")
comp_table <- table(all_meta$annotated_clusters, all_meta$Condition)
comp_pct <- prop.table(comp_table, margin = 2) * 100
print(round(comp_pct, 2))
