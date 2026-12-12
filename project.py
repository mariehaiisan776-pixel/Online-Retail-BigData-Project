
# ============================================================
# ONLINE RETAIL SALES & RETURNS ANALYTICS
# Big Data Project using Apache Spark (PySpark)
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import time

from pyspark.sql import SparkSession

from pyspark.sql.functions import (
    col,
    sum as spark_sum,
    when,
    upper,
    trim,
    round as spark_round,
    count,
    date_format
)


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("Online_Retail_BigData_Project")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)

print("\n========== SPARK SESSION INFORMATION ==========")

print("Spark Session Created Successfully!")
print("Spark Version:", spark.version)
print("Application Name:", spark.sparkContext.appName)
print("Master:", spark.sparkContext.master)
print("Default Parallelism:", spark.sparkContext.defaultParallelism)


# ============================================================
# 3. LOAD DATASET
# ============================================================

data_path = (
    r"C:\Users\DELL\Desktop\Online_Retail_BigData_Project"
    r"\online_retail_II.csv"
)

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .option("encoding", "UTF-8")
    .csv(data_path)
)

print("\n========== DATA LOADING ==========")

print("Data Loaded Successfully!")

df.show(5, truncate=False)
df.printSchema()

total_rows = df.count()
total_columns = len(df.columns)

print("Total Rows:", total_rows)
print("Total Columns:", total_columns)


# ============================================================
# 4. DATA QUALITY ANALYSIS
# ============================================================

print("\n========== DATA QUALITY ANALYSIS ==========")

# 4.1 Missing Values

print("\nMissing Values:")

missing_values = df.select([
    spark_sum(
        when(col(c).isNull(), 1).otherwise(0)
    ).alias(c)
    for c in df.columns
])

missing_values.show(truncate=False)


# 4.2 Negative Quantities

negative_quantity = df.filter(
    col("Quantity") < 0
).count()


# 4.3 Negative Prices

negative_price = df.filter(
    col("Price") < 0
).count()


# 4.4 Cancelled Invoices

cancelled_invoices = df.filter(
    col("Invoice").startswith("C")
).count()


print("\nData Quality Statistics:")

print("Negative Quantities:", negative_quantity)
print("Negative Prices:", negative_price)
print("Cancelled Invoices:", cancelled_invoices)


# 4.5 Display Samples

print("\nNegative Quantity Samples:")

df.filter(
    col("Quantity") < 0
).show(10, truncate=False)


print("\nNegative Price Samples:")

df.filter(
    col("Price") < 0
).show(10, truncate=False)


print("\nCancelled Invoice Samples:")

df.filter(
    col("Invoice").startswith("C")
).show(10, truncate=False)


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

print("\n========== FEATURE ENGINEERING ==========")

# 5.1 Transaction Type

df = df.withColumn(
    "Transaction_Type",

    when(
        upper(trim(col("Description"))) == "ADJUST BAD DEBT",
        "Adjustment"
    )

    .when(
        col("Price") < 0,
        "Adjustment"
    )

    .when(
        col("Invoice").startswith("C") |
        (col("Quantity") < 0),
        "Return"
    )

    .when(
        (col("Price") == 0) &
        (col("Quantity") > 0),
        "Free Item"
    )

    .when(
        (col("Quantity") > 0) &
        (col("Price") > 0),
        "Sale"
    )

    .otherwise("Other")
)

print("\nTransaction Types:")

df.groupBy(
    "Transaction_Type"
).count().show()


# 5.2 Transaction Value

df = df.withColumn(
    "Transaction_Value",
    spark_round(
        col("Quantity") * col("Price"), 2
    )
)

print("\nTransaction Value Samples:")

df.select(
    "Invoice",
    "Quantity",
    "Price",
    "Transaction_Type",
    "Transaction_Value"
).show(10, truncate=False)


# 5.3 Transaction Month

df = df.withColumn(
    "Transaction_Month",
    date_format(col("InvoiceDate"), "yyyy-MM")
)

print("\nTransaction Month Samples:")

df.select(
    "InvoiceDate",
    "Transaction_Month",
    "Transaction_Type",
    "Transaction_Value"
).show(10, truncate=False)


# ============================================================
# 6. TRANSACTION SUMMARY
# ============================================================

print("\n========== TRANSACTION SUMMARY ==========")

transaction_summary = df.groupBy(
    "Transaction_Type"
).agg(
    count("*").alias("Total_Records"),

    spark_round(
        spark_sum("Quantity"), 2
    ).alias("Total_Quantity"),

    spark_round(
        spark_sum("Transaction_Value"), 2
    ).alias("Total_Value")
)

transaction_summary.show(truncate=False)


# 6.1 Adjustment Records

print("\nAdjustment Records Sample:")

df.filter(
    col("Transaction_Type") == "Adjustment"
).select(
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "Price",
    "Transaction_Value"
).show(20, truncate=False)


# 6.2 Adjustment Analysis

adjustment_analysis = df.filter(
    col("Transaction_Type") == "Adjustment"
).groupBy(
    "Price"
).agg(
    count("*").alias("Records_Count"),

    count("Description").alias(
        "Records_With_Description"
    ),

    spark_round(
        spark_sum("Transaction_Value"), 2
    ).alias("Total_Value")
).orderBy("Price")

print("\nAdjustment Analysis:")

adjustment_analysis.show(20, truncate=False)


# 6.3 Feature Validation

print("\n========== FEATURE VALIDATION ==========")

feature_validation = df.select(
    spark_sum(
        when(col("Transaction_Type").isNull(), 1).otherwise(0)
    ).alias("Missing_Type"),

    spark_sum(
        when(col("Transaction_Value").isNull(), 1).otherwise(0)
    ).alias("Missing_Value"),

    spark_sum(
        when(col("Transaction_Month").isNull(), 1).otherwise(0)
    ).alias("Missing_Month")
)

feature_validation.show()

print("Total Records:", df.count())
print("Total Columns:", len(df.columns))

print("\nProject Preparation Completed Successfully!")


# ============================================================
# 7. MONTHLY SALES & RETURNS ANALYSIS
# ============================================================

print("\n========== MONTHLY SALES ANALYSIS ==========")

monthly_analysis = df.filter(
    col("Transaction_Type").isin("Sale", "Return")
).groupBy(
    "Transaction_Month"
).agg(
    spark_round(
        spark_sum(
            when(
                col("Transaction_Type") == "Sale",
                col("Transaction_Value")
            ).otherwise(0)
        ), 2
    ).alias("Total_Sales"),

    spark_round(
        spark_sum(
            when(
                col("Transaction_Type") == "Return",
                col("Transaction_Value")
            ).otherwise(0)
        ), 2
    ).alias("Total_Returns")
).orderBy("Transaction_Month")

monthly_analysis.show(30, truncate=False)


# ============================================================
# 8. SALES BY COUNTRY
# ============================================================

print("\n========== SALES BY COUNTRY ==========")

country_analysis = df.filter(
    col("Transaction_Type") == "Sale"
).groupBy(
    "Country"
).agg(
    spark_round(
        spark_sum("Transaction_Value"), 2
    ).alias("Total_Sales"),

    count("*").alias("Total_Transactions")
).orderBy(
    col("Total_Sales").desc()
)

country_analysis.show(20, truncate=False)


# ============================================================
# 9. BEST-SELLING PRODUCTS ANALYSIS
# ============================================================

print("\n========== BEST-SELLING PRODUCTS ==========")

product_analysis = df.filter(
    col("Transaction_Type") == "Sale"
).groupBy(
    "StockCode",
    "Description"
).agg(
    spark_sum("Quantity").alias("Total_Quantity"),

    spark_round(
        spark_sum("Transaction_Value"), 2
    ).alias("Total_Sales"),

    count("*").alias("Total_Transactions")
).orderBy(
    col("Total_Sales").desc()
)

product_analysis.show(20, truncate=False)


# ============================================================
# 10. RETURNS ANALYSIS
# ============================================================

print("\n========== RETURNS ANALYSIS ==========")

returns_analysis = df.filter(
    col("Transaction_Type") == "Return"
).groupBy(
    "StockCode",
    "Description"
).agg(
    spark_sum("Quantity").alias("Returned_Quantity"),

    spark_round(
        spark_sum("Transaction_Value"), 2
    ).alias("Total_Return_Value"),

    count("*").alias("Return_Transactions")
).orderBy(
    col("Returned_Quantity").asc()
)

returns_analysis.show(20, truncate=False)


# ============================================================
# 11. NET SALES ANALYSIS
# ============================================================

print("\n========== NET SALES ANALYSIS ==========")

net_sales_analysis = df.filter(
    col("Transaction_Type").isin("Sale", "Return")
).groupBy().agg(
    spark_round(
        spark_sum(
            when(
                col("Transaction_Type") == "Sale",
                col("Transaction_Value")
            ).otherwise(0)
        ), 2
    ).alias("Total_Sales"),

    spark_round(
        spark_sum(
            when(
                col("Transaction_Type") == "Return",
                col("Transaction_Value")
            ).otherwise(0)
        ), 2
    ).alias("Total_Returns")
).withColumn(
    "Net_Sales",
    spark_round(
        col("Total_Sales") + col("Total_Returns"), 2
    )
)

net_sales_analysis.show(truncate=False)


# ============================================================
# 12. PARTITIONING ANALYSIS
# ============================================================

print("\n========== PARTITIONING ANALYSIS ==========")

current_partitions = df.rdd.getNumPartitions()

print("Current Number of Partitions:", current_partitions)


# Repartition

df_repartitioned = df.repartition(4)

print(
    "Partitions After Repartition:",
    df_repartitioned.rdd.getNumPartitions()
)


# Coalesce

df_coalesced = df.coalesce(4)

print(
    "Partitions After Coalesce:",
    df_coalesced.rdd.getNumPartitions()
)


# ============================================================
# 13. PARTITION EXECUTION TIME COMPARISON
# ============================================================

print("\n========== PARTITION EXECUTION TIME ==========")

# Original DataFrame

start_time = time.time()

df.count()

original_time = time.time() - start_time


# Repartitioned DataFrame

start_time = time.time()

df_repartitioned.count()

repartition_time = time.time() - start_time


# Coalesced DataFrame

start_time = time.time()

df_coalesced.count()

coalesce_time = time.time() - start_time


print(
    "Original Execution Time:",
    original_time,
    "seconds"
)

print(
    "Repartition Execution Time:",
    repartition_time,
    "seconds"
)

print(
    "Coalesce Execution Time:",
    coalesce_time,
    "seconds"
)


# ============================================================
# 14. TRANSFORMATIONS AND ACTIONS
# ============================================================

print("\n========== TRANSFORMATIONS AND ACTIONS ==========")

# Transformation

sales_df = df.filter(
    col("Transaction_Type") == "Sale"
)

print("Transformation Created Successfully")


# Action

sales_count = sales_df.count()

print("Total Sales Records:", sales_count)


# ============================================================
# 15. LAZY EVALUATION
# ============================================================

print("\n========== LAZY EVALUATION ==========")

lazy_df = df.filter(
    col("Transaction_Type") == "Return"
)

print("Transformation Defined")

print("\nExecution Plan:")

lazy_df.explain()

print("\nTriggering Action...")

return_count = lazy_df.count()

print("Total Return Records:", return_count)


# ============================================================
# 16. CACHING
# ============================================================

print("\n========== CACHING ==========")

df.cache()

df.count()

print("DataFrame Cached Successfully")


# ============================================================
# 17. SPARK SQL
# ============================================================

print("\n========== SPARK SQL ==========")

df.createOrReplaceTempView("retail_data")

sales_result = spark.sql("""
    SELECT
        Transaction_Month,
        ROUND(SUM(Transaction_Value), 2) AS Monthly_Sales
    FROM retail_data
    WHERE Transaction_Type = 'Sale'
    GROUP BY Transaction_Month
    ORDER BY Transaction_Month
""")

print("\nSPARK SQL RESULTS:")

sales_result.show(10)


# Release Cache

df.unpersist()

print("Cache Released Successfully")


# ============================================================
# 18. FINAL PARTITION PERFORMANCE TEST
# ============================================================

print("\n========== FINAL PERFORMANCE TEST ==========")

partition_counts = [2, 4, 8]

for n in partition_counts:

    test_df = df.repartition(n)

    times = []

    for i in range(3):

        start = time.time()

        test_df.count()

        execution_time = time.time() - start

        times.append(execution_time)

    average_time = sum(times) / len(times)

    print(
        f"Partitions: {n} | "
        f"Average Time: {average_time:.3f} seconds"
    )


# ============================================================
# 19. CACHE PERFORMANCE TEST
# ============================================================

print("\n========== CACHE PERFORMANCE TEST ==========")

# Without Cache

start = time.time()

for i in range(3):
    df.count()

no_cache_time = time.time() - start


# With Cache

df.cache()

# First action loads data into cache

df.count()

start = time.time()

for i in range(3):
    df.count()

cache_time = time.time() - start


print(
    "Without Cache:",
    round(no_cache_time, 3),
    "seconds"
)

print(
    "With Cache:",
    round(cache_time, 3),
    "seconds"
)

df.unpersist()


# ============================================================
# 20. FINAL PROJECT RESULTS DISPLAY
# ============================================================

print("\n========== FINAL PROJECT RESULTS ==========")


# 20.1 Final Dataset Preview

print("\n1. FINAL DATASET PREVIEW")

df.select(
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "Price",
    "Country",
    "Transaction_Type",
    "Transaction_Value",
    "Transaction_Month"
).show(10, truncate=False)


# 20.2 Transaction Summary

print("\n2. TRANSACTION SUMMARY")

transaction_summary.show(truncate=False)


# 20.3 Monthly Sales Analysis

print("\n3. MONTHLY SALES ANALYSIS")

monthly_analysis.show(20, truncate=False)


# 20.4 Sales by Country

print("\n4. SALES BY COUNTRY")

country_analysis.show(10, truncate=False)


# 20.5 Best-Selling Products

print("\n5. TOP 10 BEST-SELLING PRODUCTS")

product_analysis.show(10, truncate=False)


# 20.6 Returns Analysis

print("\n6. TOP 10 RETURNED PRODUCTS")

returns_analysis.show(10, truncate=False)


# 20.7 Net Sales Analysis

print("\n7. NET SALES ANALYSIS")

net_sales_analysis.show(truncate=False)


# ============================================================
# 21. EXPORT RESULTS TO CSV
# ============================================================

print("\n========== EXPORTING PROJECT RESULTS ==========")

output_path = (
    r"C:\Users\DELL\Desktop\Online_Retail_BigData_Project"
    r"\Results"
)


# 21.1 Export Final Dataset Preview

df.limit(1000).select(
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "Price",
    "Country",
    "Transaction_Type",
    "Transaction_Value",
    "Transaction_Month"
).coalesce(1).write.mode(
    "overwrite"
).option(
    "header", True
).csv(
    output_path + r"\Final_Data_Preview"
)


# 21.2 Export Transaction Summary

transaction_summary.coalesce(1).write.mode(
    "overwrite"
).option(
    "header", True
).csv(
    output_path + r"\Transaction_Summary"
)


# 21.3 Export Monthly Analysis

monthly_analysis.coalesce(1).write.mode(
    "overwrite"
).option(
    "header", True
).csv(
    output_path + r"\Monthly_Sales"
)


# 21.4 Export Country Analysis

country_analysis.coalesce(1).write.mode(
    "overwrite"
).option(
    "header", True
).csv(
    output_path + r"\Sales_By_Country"
)


# 21.5 Export Product Analysis

product_analysis.coalesce(1).write.mode(
    "overwrite"
).option(
    "header", True
).csv(
    output_path + r"\Product_Analysis"
)


# 21.6 Export Returns Analysis

returns_analysis.coalesce(1).write.mode(
    "overwrite"
).option(
    "header", True
).csv(
    output_path + r"\Returns_Analysis"
)


# 21.7 Export Net Sales

net_sales_analysis.coalesce(1).write.mode(
    "overwrite"
).option(
    "header", True
).csv(
    output_path + r"\Net_Sales"
)


print("\nAll Analysis Results Exported Successfully!")

print("\nResults Folder:")
print(output_path)


# ============================================================
# 22. PROJECT COMPLETION
# ============================================================

print("\n==========================================")
print("ONLINE RETAIL BIG DATA PROJECT")
print("COMPLETED SUCCESSFULLY!")
print("==========================================")


# ============================================================
# 23. CLOSE SPARK SESSION
# ============================================================

spark.stop()

print("Spark Session Closed Successfully!")
