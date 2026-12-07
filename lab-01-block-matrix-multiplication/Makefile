CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -Wall -Wextra -pedantic
SRC      := lab-01-block-matrix-multiplication.cpp
BIN      := build/lab1

.PHONY: all run quick plots clean

all: $(BIN)

$(BIN): $(SRC)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<

# Полный эксперимент (~35 минут), результаты в results/
run: $(BIN)
	./$(BIN) | tee results/output.txt

# Сокращённый эксперимент для быстрой проверки
quick: $(BIN)
	./$(BIN) --quick

# Графики в img/ по данным из results/
plots:
	python3 plot.py

clean:
	rm -rf build
