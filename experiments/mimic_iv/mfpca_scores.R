# MFPCA scores of the MIMIC-IV trajectories (baseline methods, Fig. 3e). Each variable is interpolated linearly to 30
# equally spaced times from t0 - 24 h to t0 + 48 h (constant outside the observed range; cohort median if unobserved)
# and standardised; univariate FPCA with 5 components per variable, 20 multivariate components.
# Usage (from the repository root): Rscript experiments/mimic_iv/mfpca_scores.R
#   --long_path results/mimic_iv/baselines/mfpca/longitudinal.csv --out_dir results/mimic_iv/baselines/mfpca
suppressPackageStartupMessages({ library(data.table); library(funData); library(MFPCA) })
args <- commandArgs(trailingOnly=TRUE)
arg <- function(k, default=NULL) { i <- which(args==k); if(length(i)==0 || i==length(args)) default else args[[i+1]] }
long_path <- arg('--long_path'); out_dir <- arg('--out_dir')
n_grid <- as.integer(arg('--n_grid','30')); n_components <- as.integer(arg('--n_components','20'))
if(is.null(long_path) || is.null(out_dir)) stop('Required: --long_path --out_dir')
dir.create(out_dir, recursive=TRUE, showWarnings=FALSE)
x <- fread(long_path)
need <- c('patient_id','time','var_name','value'); if(!all(need %in% names(x))) stop('Input must contain: patient_id,time,var_name,value')
x[, patient_id:=as.character(patient_id)]; x[, time:=as.numeric(time)]; x[, value:=as.numeric(value)]
x <- x[is.finite(time) & is.finite(value) & time >= -24 & time <= 48]
x <- x[, .(value=mean(value)), by=.(patient_id,time,var_name)]
features <- sort(unique(x$var_name)); grid <- seq(-24,48,length.out=n_grid)
counts <- x[, .(n_time=uniqueN(time), n_obs=.N), by=patient_id]
ids <- counts[n_time >= 2, patient_id]
x <- x[patient_id %in% ids]
global <- x[, .(fill=median(value,na.rm=TRUE)), by=var_name]
setkey(global,var_name); setkey(x,var_name)
arrays <- vector('list',length(features)); names(arrays)<-features
for(v in features) {
  z <- x[var_name==v]; fill <- global[J(v),fill]; mat <- matrix(fill,nrow=length(ids),ncol=n_grid)
  for(i in seq_along(ids)) {
    q <- z[patient_id==ids[[i]]][order(time)]
    if(nrow(q)>=2) mat[i,] <- approx(q$time,q$value,xout=grid,rule=2,ties=mean)$y
    else if(nrow(q)==1) mat[i,] <- q$value[[1]]
  }
  mu <- mean(mat); sdv <- sd(as.vector(mat)); if(!is.finite(sdv)||sdv<1e-8) sdv<-1
  arrays[[v]] <- (mat-mu)/sdv
}
cat(sprintf('MIMIC MFPCA hourly input: N=%d, T=%d, D=%d, range=[-24,48] hours\n',length(ids),n_grid,length(features)))
fd <- multiFunData(lapply(arrays,function(mat) funData(argvals=grid,X=mat)))
uniexp <- lapply(features,function(v) list(type='uFPCA',npc=min(5,n_grid-1)))
fit <- MFPCA(fd,M=n_components,uniExpansions=uniexp,fit=TRUE)
s <- as.data.frame(fit$scores); names(s)<-paste0('score_',seq_len(ncol(s))); s <- cbind(patient_id=ids,s)
fwrite(s,file.path(out_dir,'mfpca_scores.csv')); fwrite(data.table(var_name=features),file.path(out_dir,'feature_names.csv')); fwrite(data.table(t_hour=grid),file.path(out_dir,'time_grid_hours.csv'))
fwrite(counts[patient_id %in% ids],file.path(out_dir,'patient_time_support.csv'))
cat('Saved ',file.path(out_dir,'mfpca_scores.csv'),'\n')
