#!/usr/bin/env Rscript
# Emit sidecar datasets/<pkg>/<name>.schema.json for every R data.frame hea
# loads (a bundled CSV or rdatasets' copy) whose column types a CSV round trip
# loses: factor type (quoted numeric-ish levels re-parse as integer, character
# levels as character), and the storage mode of columns a reader re-types — a
# double whose values are all whole numbers reads as integer, an integer with
# NAs reads as double (pandas), a character column of numbers reads as a
# number, a logical with NAs reads as something else.
#
# Strategy: re-fetch each data.frame from R and dump {factors: {col: {levels,
# ordered}}, storage: {col: "double" | "integer" | "character" | "logical"}}
# for the columns at risk. Any other key already in a sidecar ("bundled") is
# kept. Datasets that aren't found in `data()` and aren't in the `special`
# list are skipped silently — schemas only exist where needed.
#
# Idempotent: re-running overwrites schemas; a sidecar left with nothing to
# say is removed.

suppressPackageStartupMessages({
  library(tools)
  library(jsonlite)
})

OUT_ROOT <- "datasets"
PKGS <- c("datasets", "MASS", "nlme", "lme4", "mgcv", "faraway", "gamair",
          "splines", "stats")

# Mirrors tests/scripts/export_data.R: custom-fetched data.frames keyed by (pkg, name).
special <- list(
  list(pkg = "mgcv", name = "gamSim_eg1",
       fn = function() { set.seed(2); mgcv::gamSim(eg = 1, n = 400, verbose = FALSE) }),
  list(pkg = "mgcv", name = "gamSim_eg2",
       fn = function() { set.seed(2); mgcv::gamSim(eg = 2, n = 400, verbose = FALSE)$data }),
  list(pkg = "mgcv", name = "gamSim_eg4",
       fn = function() { set.seed(2); mgcv::gamSim(eg = 4, n = 400, verbose = FALSE) }),
  list(pkg = "mgcv", name = "gamSim_eg5",
       fn = function() { set.seed(2); mgcv::gamSim(eg = 5, n = 400, verbose = FALSE) }),
  list(pkg = "mgcv", name = "gamSim_eg6",
       fn = function() { set.seed(2); mgcv::gamSim(eg = 6, n = 400, verbose = FALSE) }),
  list(pkg = "lme4", name = "InstEval_sample",
       fn = function() {
         set.seed(3); d <- lme4::InstEval; d[sample(nrow(d), 5000), ]
       })
)

# datasets/R/ mirrors the built-in `datasets` package.
pkg_dir <- function(pkg) if (pkg == "datasets") "R" else pkg

schema_path <- function(pkg, name) {
  file.path(OUT_ROOT, pkg_dir(pkg), paste0(name, ".schema.json"))
}

# R's storage mode of each column a CSV round trip would re-type.
storage_at_risk <- function(df) {
  out <- list()
  for (col in names(df)) {
    v <- df[[col]]
    if (is.factor(v) || is.matrix(v) || !is.atomic(v) || !is.null(oldClass(v))) next
    mode <- switch(typeof(v),
      double = if (all(is.na(v) | (is.finite(v) & v == round(v)))) "double",
      integer = if (anyNA(v)) "integer",
      character = if (all(is.na(v) | !is.na(suppressWarnings(as.numeric(v))))) "character",
      logical = if (anyNA(v)) "logical",
      NULL)
    if (!is.null(mode)) out[[col]] <- mode
  }
  out
}

# Emit (or delete) schema for df at (pkg, name). Returns TRUE if written.
emit_schema <- function(df, pkg, name) {
  fac_cols <- names(df)[vapply(df, is.factor, logical(1))]
  path <- schema_path(pkg, name)
  keep <- if (file.exists(path)) {
    old <- jsonlite::fromJSON(path, simplifyVector = FALSE)
    old[setdiff(names(old), c("factors", "storage"))]
  } else list()
  facs <- list()
  for (col in fac_cols) {
    facs[[col]] <- list(
      levels  = as.character(levels(df[[col]])),
      ordered = is.ordered(df[[col]])
    )
  }
  sch <- keep
  if (length(facs)) sch$factors <- facs
  storage <- storage_at_risk(df)
  if (length(storage)) sch$storage <- storage
  if (length(sch) == 0L) {
    # Keep tree tidy: no schema file means "nothing to restore".
    if (file.exists(path)) file.remove(path)
    return(FALSE)
  }
  dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
  writeLines(toJSON(sch, auto_unbox = TRUE, pretty = TRUE), path)
  TRUE
}

# ---- backfill ---------------------------------------------------------------

n_emitted <- 0; n_nofac <- 0; n_missing <- 0

# 1. data()-based datasets
for (pkg in PKGS) {
  if (!requireNamespace(pkg, quietly = TRUE)) next
  idx <- tryCatch(data(package = pkg)$results, error = function(e) NULL)
  if (is.null(idx) || nrow(idx) == 0) next

  for (i in seq_len(nrow(idx))) {
    item <- idx[i, "Item"]
    name <- sub(" \\(.*$", "", item)
    file <- if (grepl("\\(", item)) sub("^.*\\((.*)\\)$", "\\1", item) else name

    df <- tryCatch({
      e <- new.env()
      data(list = file, package = pkg, envir = e)
      get(name, envir = e)
    }, error = function(err) NULL, warning = function(w) NULL)
    if (is.null(df) || !is.data.frame(df)) { n_missing <- n_missing + 1; next }

    if (emit_schema(df, pkg, name)) n_emitted <- n_emitted + 1 else n_nofac <- n_nofac + 1
  }
}

# 2. Special fetchers
for (sp in special) {
  csv <- file.path(OUT_ROOT, pkg_dir(sp$pkg), paste0(sp$name, ".csv"))
  if (!file.exists(csv)) next
  if (!requireNamespace(sp$pkg, quietly = TRUE)) next
  df <- tryCatch(sp$fn(), error = function(e) NULL)
  if (is.null(df) || !is.data.frame(df)) { n_missing <- n_missing + 1; next }
  if (emit_schema(df, sp$pkg, sp$name)) n_emitted <- n_emitted + 1 else n_nofac <- n_nofac + 1
}

cat(sprintf("schemas: %d emitted, %d skipped (nothing to restore), %d not-fetchable\n",
            n_emitted, n_nofac, n_missing))
