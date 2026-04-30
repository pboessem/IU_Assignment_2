"""Practical assignment DLMDSPWP01 - Programming with Python.

This module loads training, test and ideal-function data from CSV files,
selects for each of the four training functions the best fitting ideal
function out of the 50 provided and then assigns the test points to those 
chosen ideal functions (criterion: 
deviation <= max. training deviation * sqrt(2))

Inputs:
    train.csv, ideal.csv, test.csv
Outputs:
    data.db            - SQLite database containing the tables "train",
                         "ideal" and "test_mapping".
    visualisation.html - Bokeh visualisation of the training, ideal and
                         mapped test data.
"""

import pandas as pd
import sqlalchemy as sqla
import os
import math
from bokeh.plotting import figure, output_file, save
from bokeh.layouts import column

class NoIdealFunctionFoundError(Exception):
    """Raised when a test point cannot be mapped to any ideal function."""
    pass

class Csv_handling:
    """Base class for loading a CSV file into a DataFrame.

        On instantiation the given CSV file is loaded and exposed via
        ``self.df`` as a ``pandas.DataFrame``.
    
        The method: `to_sql_self` writes that DataFrame to a SQLAlchemy engine.
    """

    def __init__(self, filename):
        """Initialise the object and load the CSV file.

        Args:
            filename (str): Path to the CSV file.
        """
        self.filename = filename
        self.df = self._load()

    def __repr__(self):
        """Return a short, human-readable representation of the loader.

        Returns:
            str: ``"<ClassName filename rows=N cols=M>"`` - useful for
            quick debugging via ``print(obj)`` or ``repr(obj)``.
        """
        rows, cols = self.df.shape
        return (f"<{type(self).__name__} {self.filename} "
                f"rows={rows} cols={cols}>")

    def _load(self):
        """Read ``self.filename`` as CSV and return the DataFrame.

        Returns:
            pandas.DataFrame: The parsed data.

        Raises:
            FileNotFoundError: If the CSV file does not exist.
            pandas.errors.EmptyDataError: If the CSV file exists but
                contains no data.
        """
        try:
            return pd.read_csv(self.filename)
        except FileNotFoundError:
            print(f"File {self.filename} not found.")
            raise
        except pd.errors.EmptyDataError:
            print(f"File {self.filename} is empty.")
            raise

    def to_sql_self(self, engine, if_exists="replace", index=False):
        """Write ``self.df`` to a SQL table.

        The table name is derived from the file name without its
        extension (e.g. ``train.csv`` -> ``train``).

        Args:
            engine (sqlalchemy.engine.Engine): Target engine.
            if_exists (str): Behaviour if the table already exists;
                forwarded to ``DataFrame.to_sql``. Defaults to
                ``"replace"``.
            index (bool): Whether to also write the DataFrame index.
                Defaults to ``False``.
        """
        table_name = os.path.splitext(os.path.basename(self.filename))[0]
        self.df.to_sql(table_name, engine, if_exists=if_exists, index=index)

class Load_file_train(Csv_handling):
    """CSV loader for the four training functions (train.csv).

    Inherits the full behaviour of :class:`Csv_handling` and serves
    primarily as a semantic marker in the data model.
    """
    pass

class Load_file_ideal(Csv_handling):
    """CSV loader for the 50 ideal functions (ideal.csv).

    Additionally provides :meth:`best_match`, which determines via
    least-squares the ideal function that best fits a given training
    series.
    """

    def best_match(self, train_series):
        """Find the ideal function that best matches a training series.

        Computes for each of the 50 ideal columns the sum of squared
        deviations to the given training series and returns the column
        with the smallest SSE.

        Args:
            train_series (pandas.Series): Y-values of a training
                function. Must align row-wise with the x-column of the
                ideal table.

        Returns:
            tuple[int, float]: ``(best_idx, max_dev)`` - the number of
            the chosen ideal function (e.g. ``42`` for column ``y42``)
            and the maximum absolute deviation between training and
            ideal function.
        """
        ideal_columns = self.df.drop(columns="x")
        diffs = ideal_columns.sub(train_series.values, axis=0)
        sse = (diffs ** 2).sum()
        best_column = sse.idxmin()
        best_idx = int(best_column[1:])  # Extract the number from "y42"
        max_dev = diffs[best_column].abs().max()
        return best_idx, max_dev

class Load_file_test(Csv_handling):
    """CSV loader for the test data (test.csv).

    Extends :class:`Csv_handling` with :meth:`assign_point` and
    :meth:`map_all`, which assign test points to the four previously
    chosen ideal functions.
    """

    def assign_point(self, x_val, y_val, ideal_by_x, best_ideals, limits):
        """Assign a single test point to the best matching ideal function.

        Criterion: deviation <= max. training deviation * sqrt(2).
        If several ideal functions qualify, the one with the smallest
        deviation wins. Raises ``NoIdealFunctionFoundError`` if none
        qualifies.

        Args:
            x_val (float): X-value of the test point.
            y_val (float): Y-value of the test point.
            ideal_by_x (pandas.DataFrame): Ideal-functions table indexed
                by x.
            best_ideals (dict[str, int]): Mapping ``"y1".."y4"`` to the
                number of the ideal function chosen for that training
                column.
            limits (dict[str, float]): Per training column the maximum
                allowed deviation (already multiplied by sqrt(2)).

        Returns:
            dict: A row dictionary with keys ``"X"``, ``"Y"``,
            ``"Delta Y"`` and ``"No. of ideal func"``.

        Raises:
            NoIdealFunctionFoundError: If ``x_val`` is not present in
                the ideal table or no ideal function is within the
                allowed deviation.
        """
        if x_val not in ideal_by_x.index:
            raise NoIdealFunctionFoundError(
                f"x={x_val} is not present in the ideal table."
            )

        ideal_row = ideal_by_x.loc[x_val]
        best_num = None
        best_dev = float("inf")

        for train_col in ["y1", "y2", "y3", "y4"]:
            ideal_num = best_ideals[train_col]
            deviation = abs(y_val - ideal_row[f"y{ideal_num}"])
            if deviation <= limits[train_col] and deviation < best_dev:
                best_dev = deviation
                best_num = ideal_num

        if best_num is None:
            raise NoIdealFunctionFoundError(
                f"No ideal function found for point ({x_val}, {y_val})."
            )

        return {"X": x_val, "Y": y_val,
                "Delta Y": best_dev, "No. of ideal func": best_num}

    def map_all(self, ideal_df, best_ideals, max_devs):
        """Map every test point to one of the chosen ideal functions.

        Iterates over ``self.df`` row by row, computes the per-column
        deviation limits as ``max_dev * sqrt(2)`` and delegates the
        actual assignment to :meth:`assign_point`. Points that cannot
        be assigned are kept in the result with ``None`` values for
        ``Delta Y`` and ``No. of ideal func``.

        Args:
            ideal_df (pandas.DataFrame): The full ideal-functions table
                (including its ``x`` column).
            best_ideals (dict[str, int]): Mapping ``"y1".."y4"`` to the
                number of the ideal function chosen for that training
                column.
            max_devs (dict[str, float]): Per training column the maximum
                deviation between training and chosen ideal function
                (without the sqrt(2) factor).

        Returns:
            pandas.DataFrame: Mapping table with the columns ``X``,
            ``Y``, ``Delta Y`` and ``No. of ideal func``.
        """
        ideal_by_x = ideal_df.set_index("x")
        limits = {col: max_devs[col] * math.sqrt(2)
                  for col in ["y1", "y2", "y3", "y4"]}

        mapped_rows = []
        for _, row in self.df.iterrows():
            try:
                mapped_rows.append(
                    self.assign_point(row["x"], row["y"],
                                      ideal_by_x, best_ideals, limits)
                )
            except NoIdealFunctionFoundError as err:
                print(err)
                mapped_rows.append({"X": row["x"], "Y": row["y"],
                                    "Delta Y": None, "No. of ideal func": None})

        return pd.DataFrame(
            mapped_rows,
            columns=["X", "Y", "Delta Y", "No. of ideal func"]
        )

def main():
    """Run the complete workflow of the practical assignment.

    Steps:
        1. Load train.csv, ideal.csv and test.csv into DataFrames.
        2. Determine for each of the four training functions the best
           matching ideal function via least-squares and remember its
           maximum deviation.
        3. Assign test points line by line to one of the four chosen
           ideal functions (criterion: ``|y_test - y_ideal(x)|`` <=
           ``max_train_dev * sqrt(2)``).
        4. Write the training, ideal and mapping tables to a SQLite
           database (``data.db``) via SQLAlchemy.
        5. Create a Bokeh visualisation (``visualisation.html``) with
           one subplot per chosen ideal function plus one subplot for
           the unassigned test points.
    """
    # ------------------------------------------------------------------------
    # 1. create dataframe objects from csv files using Csv_handling class
    # ------------------------------------------------------------------------
    train = Load_file_train("train.csv")
    ideal = Load_file_ideal("ideal.csv")
    test = Load_file_test("test.csv")

    # ------------------------------------------------------------------------
    # 2. Find ideal function for each training set
    # ------------------------------------------------------------------------
    best_ideal = {}
    max_deviation = {}

    for train_columns in ["y1", "y2", "y3", "y4"]:
        best_ideal[train_columns], max_deviation[train_columns] = ideal.best_match(train.df[train_columns])

    # ------------------------------------------------------------------------
    # 3. Read test data line by line and assign it to the best ideal functions
    # ------------------------------------------------------------------------
    test_result = test.map_all(ideal.df, best_ideal, max_deviation)

    # ------------------------------------------------------------------------
    # 4. Create out of csv files train and ideal a Database with SQLAlchemy
    # ------------------------------------------------------------------------
    engine = sqla.create_engine("sqlite:///data.db")
    train.to_sql_self(engine)
    ideal.to_sql_self(engine)
    test_result.to_sql("test_mapping", engine, if_exists="replace", index=False)

    # ------------------------------------------------------------------------
    # 5. Visualisation with Bokeh
    # ------------------------------------------------------------------------
    output_file("visualisation.html")

    colors = {"y1": "blue", "y2": "green", "y3": "orange", "y4": "purple"}
    plots = []

    for train_col in ["y1", "y2", "y3", "y4"]:
        ideal_num = best_ideal[train_col]

        p = figure(title=f"Training {train_col} vs. Ideal y{ideal_num}",
                   x_axis_label="x", y_axis_label="y",
                   width=900, height=300)

        # Training data
        p.line(train.df["x"], train.df[train_col],
               legend_label=f"train {train_col}",
               color=colors[train_col], line_width=2)

        # Chosen ideal function
        p.line(ideal.df["x"], ideal.df[f"y{ideal_num}"],
               legend_label=f"ideal y{ideal_num}",
               color="black", line_dash="dashed", line_width=2)

        # Test points mapped to this ideal function
        mask_mapped = test_result["No. of ideal func"] == ideal_num
        if mask_mapped.any():
            p.scatter(test_result.loc[mask_mapped, "X"],
                      test_result.loc[mask_mapped, "Y"],
                      size=8, color="red",
                      legend_label="mapped test points")

        p.legend.location = "top_left"
        plots.append(p)

    # Extra plot for the test points that could not be mapped
    p_un = figure(title="Test points that could not be assigned",
                  x_axis_label="x", y_axis_label="y",
                  width=900, height=300)
    mask_un = test_result["No. of ideal func"].isna()
    if mask_un.any():
        p_un.scatter(test_result.loc[mask_un, "X"],
                     test_result.loc[mask_un, "Y"],
                     size=8, color="gray",
                     legend_label="not assigned")
    plots.append(p_un)

    save(column(*plots))


if __name__ == "__main__":
    main()


