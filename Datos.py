# mental_health_processing.py

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, when, avg, count
import sys

# ---------------------------------------------------------------------------------
# Variables y Parámetros Ajustables
# ---------------------------------------------------------------------------------
INPUT_FILE = "Mental_health_dataset1.csv"
OUTPUT_DIR = "processed_mental_health_data"
# Columnas críticas para la limpieza (si son nulas, la fila se descarta)
CRITICAL_COLUMNS = ["Age", "Gender", "Treatment"] 
# ---------------------------------------------------------------------------------


def run_batch_processing(input_path, output_path, critical_cols):
    """
    Ejecuta el pipeline de procesamiento en batch con PySpark.
    """
    try:
        # 1. Inicializar la sesión de Spark
        print("1. Inicializando Spark Session...")
        spark = SparkSession.builder \
            .appName("MentalHealthDataBatchProcessor") \
            .getOrCreate()
        
        # Ajuste para evitar muchos archivos pequeños al guardar (útil para conjuntos de datos grandes)
        spark.conf.set("spark.sql.shuffle.partitions", "4")

        # 2. Cargar el conjunto de datos
        print(f"2. Cargando datos desde: {input_path}")
        # InferSchema=True permite a Spark adivinar automáticamente los tipos de datos
        df = spark.read.csv(input_path, header=True, inferSchema=True)
        
        # Muestra el esquema y la cuenta inicial
        print("Schema inicial:")
        df.printSchema()
        print(f"Total de registros iniciales: {df.count()}")
        
        # 3. Limpieza de datos
        print("\n3. Realizando limpieza de datos...")
        
        # Limpieza A: Eliminar filas con valores nulos en columnas críticas
        df_cleaned = df.dropna(subset=critical_cols)
        print(f"Registros después de eliminar nulos en columnas críticas: {df_cleaned.count()}")

        # Limpieza B: Normalizar la columna 'Gender' a minúsculas y consolidar valores
        # Asumiendo que la columna 'Gender' puede tener variaciones como 'Male', 'male', 'M', etc.
        # Creamos una columna temporal de género normalizado (ejemplo)
        df_cleaned = df_cleaned.withColumn("Gender_Normalized", 
            when(lower(col("Gender")).isin(["male", "m"]), "Male")
            .when(lower(col("Gender")).isin(["female", "f"]), "Female")
            .otherwise("Other/Prefer not to say")
        )

        # 4. Transformación y EDA (Análisis Exploratorio)
        print("\n4. Realizando Transformación y EDA...")
        
        # Transformación A: Crear una nueva columna 'Age_Group' (Ejemplo de segmentación)
        df_transformed = df_cleaned.withColumn("Age_Group",
            when(col("Age").between(18, 25), "Joven Adulto (18-25)")
            .when(col("Age").between(26, 40), "Adulto (26-40)")
            .when(col("Age") > 40, "Maduro (> 40)")
            .otherwise("Otras Edades/Inválidas")
        )

        # EDA A: Calcular la distribución de una variable categórica (ej: 'Treatment')
        print("\n   => Frecuencia de Respuestas de Tratamiento:")
        treatment_counts = df_transformed.groupBy("Treatment").agg(count("*").alias("Total_Count"))
        treatment_counts.sort(col("Total_Count").desc()).show(truncate=False)

        # EDA B: Calcular el promedio de una columna numérica (ej: 'Age')
        print("\n   => Estadísticas de Edad:")
        df_transformed.agg(
            avg(col("Age")).alias("Edad_Promedio"),
        ).show()
        
        # 5. Almacenar los resultados procesados (Guardar en Parquet)
        print(f"\n5. Almacenando los resultados procesados en: {output_path}")
        
        # Seleccionamos las columnas relevantes antes de guardar
        final_df = df_transformed.select(
            *[c for c in df_transformed.columns if c not in ["Gender"]], # Excluye la columna original 'Gender'
            "Gender_Normalized",
            "Age_Group"
        )
        
        # Se guarda el resultado en formato Parquet (más eficiente que CSV)
        final_df.write.mode("overwrite").parquet(output_path)
        
        print(" ¡Procesamiento por lotes completado con éxito!")
        print(f"Los datos procesados están disponibles en la carpeta: {output_path}")

    except Exception as e:
        print(f"¡Ocurrió un error durante el procesamiento!: {e}", file=sys.stderr)
    finally:
        # Detiene la Spark Session
        if 'spark' in locals() and spark:
            spark.stop()


if __name__ == "__main__":
    # La función principal llama al pipeline de procesamiento
    run_batch_processing(INPUT_FILE, OUTPUT_DIR, CRITICAL_COLUMNS)