CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -Wall -Wextra -pedantic
SRC      := lab-09-power-method.cpp
BIN      := build/lab9

.PHONY: all run quick plots clean

all: $(BIN)

$(BIN): $(SRC)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<

# Расчёт по заданию и история итераций, вывод в results/
run: $(BIN)
	./$(BIN) | tee results/output.txt

# То же, что run
quick: $(BIN)
	./$(BIN)

# Графики в img/ по данным из results/
plots:
	python3 plot.py

clean:
	rm -rf build
