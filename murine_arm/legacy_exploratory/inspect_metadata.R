cat("Loading Metadata...\n")
wt_meta <- read.delim("GSE188819_WT_metadata.txt.gz", row.names = 1, check.names = FALSE)
cer_meta <- read.delim("GSE188819_CER_metadata.txt.gz", row.names = 1, check.names = FALSE)

cat("\n=========================================\n")
cat("          WT METADATA COLUMNS            \n")
cat("=========================================\n")
print(colnames(wt_meta))

cat("\n=========================================\n")
cat("          PREVIEW WT METADATA            \n")
cat("=========================================\n")
print(head(wt_meta, 3))

cat("\n=========================================\n")
cat("          RAW CELL COUNTS                \n")
cat("=========================================\n")
cat(sprintf("Wild Type Cells: %d\n", nrow(wt_meta)))
cat(sprintf("Cerulein Cells: %d\n", nrow(cer_meta)))
