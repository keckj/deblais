suppressPackageStartupMessages(library(transport))
set.seed(1)
args <- commandArgs(trailingOnly=TRUE)
n <- as.integer(args[1])
image <- function(path) {
    words <- readBin(path,integer(),2*n*n,size=4,endian="little")
    pixels <- as.numeric(words[seq(1,length(words),by=2)])
    pixels[pixels<0] <- pixels[pixels<0]+2^32
    stopifnot(all(words[seq(2,length(words),by=2)]==0))
    pgrid(matrix(pixels/sum(pixels),n,n))
}
plan <- transport(image(args[2]),image(args[3]),p=2,method="shielding",
                  threads=as.integer(Sys.getenv("OMP_NUM_THREADS")))
plan <- plan[plan$mass != 0,]
writeBin(as.double(t(cbind(plan$from-1,plan$to-1,plan$mass))),args[4],size=8,endian="little")
