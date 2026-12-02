library(AgroR)


data(pomegranate)
write.table(pomegranate,"./data/pomegranate.csv",sep=",",row.names = F)


with(pomegranate, DIC(trat, WL, ylab = "Weight loss ('%')")) # tukey
with(pomegranate, DIC(trat, WL, mcomp = "sk", ylab = "Weight loss ('%')"))
with(pomegranate, DIC(trat, WL, mcomp = "duncan", ylab = "Weight loss ('%')"))



