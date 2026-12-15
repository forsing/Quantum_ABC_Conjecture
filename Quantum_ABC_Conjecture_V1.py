# Quantum_ABC_Conjecture 



# ======================================================================
# Quantum_ABC_Conjecture_V1.py
# ======================================================================
#
# Quantum ABC Conjecture V1
#
# Prime Factorization
# Arithmetic Radicals
# Conditional Multiplicative Dependencies
# Quantum Prime Interference
# Boolean Lattice Mobius Inversion
# Exact Arithmetic Mask MAP
#
# Loto 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# ======================================================================
#
# OSNOVNA IDEJA
#
# Svaki broj od 1 do 39 ima jedinstvenu faktorizaciju.
#
# Koristim 12 prostih brojeva:
#
# 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37
#
# Radikal broja predstavlja proizvod njegovih razlicitih
# prostih faktora.
#
# Radikal proizvoda sedam brojeva predstavlja zajednicku
# multiplikativnu strukturu sedmorke.
#
# Svaki prost faktor dobija jedan kubit.
#
# 12 kubita daje 4096 aritmetickih maski.
#
# Istorijski prelazi odredjuju:
#
# - uslovnu aktivnost prostih faktora
# - zavisnosti izmedju parova prostih faktora
# - fazne parametre kvantnog kola
# - razlike izmedju brojeva istog radikala
#
# Qiskit neposredno odredjuje kvantnu komponentu
# zajednicke prediktivne raspodele.
#
# Mobiusova inverzija daje tacnu kombinatornu normalizaciju.
#
# Dinamicko programiranje odredjuje globalni dozvoljeni MAP.
#
# ======================================================================


import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import random
import re
import math

from pathlib import Path
from itertools import combinations
from dataclasses import dataclass

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV FAJLOVI
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

PRIMES = np.asarray(
    [
        2, 3, 5, 7,
        11, 13, 17, 19,
        23, 29, 31, 37
    ],
    dtype=np.int64
)

QUBITS = len(PRIMES)

MASK_SPACE = 1 << QUBITS

TOTAL_COMBINATIONS = math.comb(
    N,
    K
)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

MAX_CONSECUTIVE = 4

DETAILS = False

EPS = 1.0e-14


# ======================================================================
# PARAMETRI MODELA
#
# bandwidth:
# sirina aritmeticke slicnosti istorijskih ulaza.
#
# phase_gain:
# intenzitet uslovnih kvantnih faza.
#
# quantum_power:
# jacina kvantne komponente raspodele.
#
# Parametri se biraju iskljucivo na validaciji.
# ======================================================================

BANDWIDTHS = (
    0.55,
    1.20,
    2.50,
)

PHASE_GAINS = (
    0.65,
    1.40,
)

QUANTUM_POWERS = (
    0.20,
    0.55,
    1.00,
)


@dataclass(frozen=True)
class Parameters:

    bandwidth: float
    phase_gain: float
    quantum_power: float


PARAMETER_GRID = tuple(
    Parameters(
        bandwidth,
        phase_gain,
        quantum_power
    )
    for bandwidth in BANDWIDTHS
    for phase_gain in PHASE_GAINS
    for quantum_power in QUANTUM_POWERS
)


# ======================================================================
# STRUKTURE PODATAKA
# ======================================================================

@dataclass
class ArithmeticStatistics:

    single_angles: np.ndarray
    pair_angles: np.ndarray
    number_weights: np.ndarray
    effective_history: float


@dataclass
class CombinationSpace:

    masks: np.ndarray
    multiplicity: np.ndarray
    inclusion: np.ndarray
    reachable: np.ndarray


@dataclass
class JointDistribution:

    quantum_probabilities: np.ndarray
    quantum_factors: np.ndarray
    number_weights: np.ndarray
    structural_mass: np.ndarray
    partition: float


@dataclass
class ModelResult:

    path: Path
    draws: np.ndarray
    parameters: Parameters

    validation: float
    test: float

    next_numbers: tuple
    next_probability: float

    quantum_probabilities: np.ndarray
    number_weights: np.ndarray
    structural_mass: np.ndarray

    arithmetic_mask: int


# ======================================================================
# UCITAVANJE CSV FAJLOVA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl ne postoji: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = re.split(
                r"[,;\s]+",
                line
            )

            if len(fields) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Ocekivano je 7 brojeva."
                )

            try:

                numbers = tuple(
                    int(value)
                    for value in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Neispravna numericka vrednost."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Duplirani brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Broj van intervala 1-39."
                )

            rows.append(sorted(numbers))

    draws = np.asarray(
        rows,
        dtype=np.int16
    )

    if len(draws) < 100:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws - 1


# ======================================================================
# PROSTA FAKTORIZACIJA
#
# n = proizvod_p p**v_p(n)
#
# v_p(n) predstavlja eksponent prostog faktora p.
#
# Primer:
#
# 12 = 2**2 * 3
#
# v_2(12) = 2
# v_3(12) = 1
#
# rad(12) = 2 * 3 = 6
#
# Broj 1 nema proste faktore.
# Njegova maska je 0.
# ======================================================================

def build_factorization():

    exponents = np.zeros(
        (N, QUBITS),
        dtype=np.int16
    )

    masks = np.zeros(
        N,
        dtype=np.int32
    )

    radicals = np.ones(
        N,
        dtype=np.int64
    )

    for index in range(N):

        number = index + 1
        remainder = number

        for bit, prime_value in enumerate(
            PRIMES
        ):

            prime = int(
                prime_value
            )

            while remainder % prime == 0:

                exponents[
                    index,
                    bit
                ] += 1

                remainder //= prime

            if exponents[index, bit] > 0:

                masks[index] |= (
                    1 << bit
                )

                radicals[index] *= prime

        if remainder != 1:

            raise RuntimeError(
                f"Nepotpuna faktorizacija broja {number}."
            )

        reconstructed = 1

        for bit, prime_value in enumerate(
            PRIMES
        ):

            reconstructed *= (
                int(prime_value)
                ** int(exponents[index, bit])
            )

        if reconstructed != number:

            raise RuntimeError(
                f"Pogresna faktorizacija broja {number}."
            )

    return exponents, masks, radicals


(
    NUMBER_EXPONENTS,
    NUMBER_MASKS,
    NUMBER_RADICALS
) = build_factorization()


ALL_MASKS = np.arange(
    MASK_SPACE,
    dtype=np.int32
)

PRIME_BITS = np.left_shift(
    np.int32(1),
    np.arange(
        QUBITS,
        dtype=np.int32
    )
)

MASK_ACTIVITY = (
    (
        ALL_MASKS[:, None]
        & PRIME_BITS[None, :]
    ) != 0
).astype(np.float64)


PAIR_A, PAIR_B = np.triu_indices(
    QUBITS,
    k=1
)


# ======================================================================
# ARITMETICKA MASKA SEDMORKE
#
# M(S) = OR svih maski brojeva iz S.
#
# Maska odgovara radikalu proizvoda sedam brojeva.
# ======================================================================

def combination_mask(numbers):

    indices = np.asarray(
        numbers,
        dtype=np.intp
    )

    return int(
        np.bitwise_or.reduce(
            NUMBER_MASKS[indices]
        )
    )


def radical_from_mask(mask):

    radical = 1

    for bit, prime in enumerate(
        PRIMES
    ):

        if mask & (1 << bit):

            radical *= int(
                prime
            )

    return radical


# ======================================================================
# ARITMETICKA ISTORIJA
#
# Cuva:
#
# - prisustvo pojedinacnih brojeva
# - eksponente proizvoda sedmorke
# - radikalnu masku sedmorke
# - prisustvo prostih faktora
#
# Transformacija svakog reda je nezavisna od ostalih redova.
#
# Nema standardizacije preko buducih kola.
# ======================================================================

class ArithmeticHistory:

    def __init__(self, draws):

        self.draws = draws
        self.size = len(draws)

        self.membership = np.zeros(
            (self.size, N),
            dtype=np.float64
        )

        self.membership[
            np.arange(self.size)[:, None],
            draws
        ] = 1.0

        self.exponents = NUMBER_EXPONENTS[
            draws
        ].sum(
            axis=1,
            dtype=np.int32
        ).astype(np.float64)

        self.masks = np.bitwise_or.reduce(
            NUMBER_MASKS[draws],
            axis=1
        )

        self.activity = MASK_ACTIVITY[
            self.masks
        ]

        # Logaritam eksponenata kontrolise uticaj
        # visokih potencija malih prostih brojeva.

        self.log_exponents = np.log1p(
            self.exponents
        )

        # Visak prostih faktora iznad radikala.

        self.excess = (
            self.exponents
            - self.activity
        )

        self.log_excess = np.log1p(
            self.excess
        )

        # Kumulativne statistike poznatih rezultata.
        #
        # Red t sadrzi samo rezultate indeksa manjih od t.

        self.number_prefix = np.vstack(
            (
                np.zeros(
                    (1, N),
                    dtype=np.float64
                ),
                np.cumsum(
                    self.membership,
                    axis=0
                )
            )
        )

        self.prime_prefix = np.vstack(
            (
                np.zeros(
                    (1, QUBITS),
                    dtype=np.float64
                ),
                np.cumsum(
                    self.activity,
                    axis=0
                )
            )
        )

        pair_activity = (
            self.activity[:, PAIR_A]
            * self.activity[:, PAIR_B]
        )

        self.pair_activity = pair_activity

        self.pair_prefix = np.vstack(
            (
                np.zeros(
                    (1, len(PAIR_A)),
                    dtype=np.float64
                ),
                np.cumsum(
                    pair_activity,
                    axis=0
                )
            )
        )

        if not np.all(
            self.membership.sum(axis=1) == K
        ):

            raise RuntimeError(
                "Neispravna aritmeticka istorija."
            )


# ======================================================================
# MOBIUSOVA INVERZIJA NA BULOVOJ MREZI
#
# Ako je:
#
# F(M) = suma_{S podskup M} f(S)
#
# onda Mobiusovom inverzijom dobijamo f(M).
#
# Koristimo celobrojnu aritmetiku.
# ======================================================================

def mobius_inverse(values, bits):

    result = np.asarray(
        values,
        dtype=np.int64
    ).copy()

    expected = 1 << bits

    if result.shape[0] != expected:

        raise ValueError(
            "Pogresna dimenzija Mobiusove inverzije."
        )

    for bit in range(bits):

        step = 1 << bit

        shape = (
            -1,
            2 * step
        ) + result.shape[1:]

        blocks = result.reshape(
            shape
        )

        blocks[:, step:] -= (
            blocks[:, :step]
        )

    return result


# ======================================================================
# TACNA KOMBINATORIKA ARITMETICKIH MASKI
#
# Za masku M definisemo:
#
# A(M) = broj pojedinacnih brojeva ciji su svi
# prosti faktori sadrzani u M.
#
# Broj sedmorki cija je maska podskup M:
#
# C(A(M), 7)
#
# Mobiusovom inverzijom dobijamo broj sedmorki
# cija je maska tacno M.
#
# Takodje racunamo:
#
# I(M,i) = broj sedmorki maske M koje sadrze broj i.
#
# Ovo omogucava egzaktnu normalizaciju raspodele
# bez enumeracije svih sedmorki tokom ucenja.
# ======================================================================

def build_combination_space(
    number_masks,
    bits,
    k
):

    n = len(number_masks)

    mask_count = 1 << bits

    masks = np.arange(
        mask_count,
        dtype=np.int32
    )

    allowed = (
        (
            masks[:, None]
            & number_masks[None, :]
        )
        == number_masks[None, :]
    )

    available = allowed.sum(
        axis=1,
        dtype=np.int32
    )

    choose_k = np.asarray(
        [
            math.comb(i, k)
            if i >= k else 0
            for i in range(n + 1)
        ],
        dtype=np.int64
    )

    choose_remaining = np.asarray(
        [
            math.comb(i - 1, k - 1)
            if i >= k else 0
            for i in range(n + 1)
        ],
        dtype=np.int64
    )

    subset_count = choose_k[
        available
    ]

    subset_inclusion = (
        allowed.astype(np.int64)
        * choose_remaining[available, None]
    )

    multiplicity = mobius_inverse(
        subset_count,
        bits
    )

    inclusion = mobius_inverse(
        subset_inclusion,
        bits
    )

    if np.any(multiplicity < 0):

        raise RuntimeError(
            "Negativna visestrukost aritmeticke maske."
        )

    if np.any(inclusion < 0):

        raise RuntimeError(
            "Negativna kombinatorna zastupljenost."
        )

    expected_total = math.comb(
        n,
        k
    )

    if int(multiplicity.sum()) != expected_total:

        raise RuntimeError(
            "Nepotpuna kombinatorna normalizacija."
        )

    if not np.array_equal(
        inclusion.sum(axis=1),
        k * multiplicity
    ):

        raise RuntimeError(
            "Neispravan zbir pojedinacnih zastupljenosti."
        )

    expected_per_number = math.comb(
        n - 1,
        k - 1
    )

    if not np.all(
        inclusion.sum(axis=0)
        == expected_per_number
    ):

        raise RuntimeError(
            "Neispravan broj sedmorki po pojedinacnom broju."
        )

    reachable = multiplicity > 0

    return CombinationSpace(
        masks=masks,
        multiplicity=multiplicity,
        inclusion=inclusion.astype(np.float64),
        reachable=reachable
    )


# ======================================================================
# ARITMETICKA UDALJENOST
#
# Trenutni ulaz je poslednje poznato kolo t-1.
#
# Uporedjujemo ga sa istorijskim ulazima:
#
# 0, 1, ..., t-2
#
# Njihovi poznati naredni rezultati su:
#
# 1, 2, ..., t-1
#
# Udaljenost obuhvata:
#
# 1. Razlicite proste faktore.
# 2. Razlicite eksponente prostih faktora.
# 3. Razlicite viskove faktora iznad radikala.
#
# Svi istorijski prelazi imaju pozitivan doprinos.
# ======================================================================

def arithmetic_distances(
    history,
    target_index
):

    t = target_index

    if not 2 <= t <= history.size:

        raise ValueError(
            "Neispravan indeks aritmeticke predikcije."
        )

    activity_difference = np.abs(
        history.activity[:t - 1]
        - history.activity[t - 1]
    ).sum(
        axis=1
    )

    exponent_difference = np.abs(
        history.log_exponents[:t - 1]
        - history.log_exponents[t - 1]
    ).sum(
        axis=1
    )

    excess_difference = np.abs(
        history.log_excess[:t - 1]
        - history.log_excess[t - 1]
    ).sum(
        axis=1
    )

    distances = (
        activity_difference
        + 0.50 * exponent_difference
        + 0.25 * excess_difference
    )

    if np.any(distances < 0.0):

        raise RuntimeError(
            "Negativna aritmeticka udaljenost."
        )

    return distances


# ======================================================================
# USLOVNE MULTIPLIKATIVNE STATISTIKE
#
# K_s = exp(-distance_s / bandwidth)
#
# Ciljne statistike racunaju se samo iz poznatih
# istorijskih narednih kola.
#
# Za kvantne faze koristimo odstupanje uslovnih
# aktivnosti od naucenih ukupnih aktivnosti.
#
# Efektivna velicina istorije kontrolise jacinu
# odstupanja kod malog broja slicnih prelaza.
# ======================================================================

def conditional_statistics(
    history,
    target_index,
    distances,
    bandwidth
):

    t = target_index

    count = t - 1

    log_kernel = (
        -distances / bandwidth
    )

    log_kernel -= np.max(
        log_kernel
    )

    kernel = np.exp(
        log_kernel
    )

    mass = float(
        kernel.sum()
    )

    if not np.isfinite(mass) or mass <= EPS:

        raise RuntimeError(
            "Nestala aritmeticka masa istorije."
        )

    kernel /= mass

    effective_history = (
        1.0 / float(
            np.dot(
                kernel,
                kernel
            )
        )
    )

    reliability = (
        effective_history
        / (effective_history + QUBITS)
    )

    # --------------------------------------------------------------
    # Poznate naredne sedmorke.
    # --------------------------------------------------------------

    target_numbers = history.membership[
        1:t
    ]

    target_primes = history.activity[
        1:t
    ]

    target_pairs = history.pair_activity[
        1:t
    ]

    # --------------------------------------------------------------
    # Uslovne aktivnosti.
    # --------------------------------------------------------------

    conditional_numbers = np.einsum(
        "i,ij->j",
        kernel,
        target_numbers,
        optimize=False
    )

    conditional_primes = np.einsum(
        "i,ij->j",
        kernel,
        target_primes,
        optimize=False
    )

    conditional_pairs = np.einsum(
        "i,ij->j",
        kernel,
        target_pairs,
        optimize=False
    )

    # --------------------------------------------------------------
    # Istorijske referentne aktivnosti iz istog dostupnog perioda.
    # --------------------------------------------------------------

    global_numbers = (
        history.number_prefix[t]
        - history.number_prefix[1]
    ) / count

    global_primes = (
        history.prime_prefix[t]
        - history.prime_prefix[1]
    ) / count

    global_pairs = (
        history.pair_prefix[t]
        - history.pair_prefix[1]
    ) / count

    # --------------------------------------------------------------
    # Kvantne faze pojedinacnih prostih faktora.
    # --------------------------------------------------------------

    prime_variance = (
        global_primes
        * (1.0 - global_primes)
    )

    single_signal = np.divide(
        conditional_primes - global_primes,
        np.sqrt(prime_variance),
        out=np.zeros_like(global_primes),
        where=prime_variance > EPS
    )

    single_angles = (
        reliability
        * np.tanh(single_signal)
    )

    # --------------------------------------------------------------
    # Uslovne zavisnosti prostih faktora.
    #
    # Racunam promenu kovarijanse prema istorijskoj
    # referentnoj kovarijansi.
    # --------------------------------------------------------------

    conditional_covariance = (
        conditional_pairs
        - conditional_primes[PAIR_A]
        * conditional_primes[PAIR_B]
    )

    global_covariance = (
        global_pairs
        - global_primes[PAIR_A]
        * global_primes[PAIR_B]
    )

    covariance_difference = (
        conditional_covariance
        - global_covariance
    )

    pair_scale = np.sqrt(
        prime_variance[PAIR_A]
        * prime_variance[PAIR_B]
    )

    pair_signal = np.divide(
        covariance_difference,
        pair_scale,
        out=np.zeros_like(
            covariance_difference
        ),
        where=pair_scale > EPS
    )

    pair_angles = (
        reliability
        * np.tanh(pair_signal)
    )

    # --------------------------------------------------------------
    # Razlikovanje pojedinacnih brojeva istog radikala.
    #
    # Koristim relativnu promenu uslovne aktivnosti
    # prema naucenoj istorijskoj aktivnosti.
    #
    # Primer:
    #
    # 2, 4, 8, 16 i 32 imaju isti radikal.
    #
    # Njihovi uslovni istorijski prelazi mogu biti razliciti.
    # --------------------------------------------------------------

    denominator = (
        conditional_numbers
        + global_numbers
    )

    relative_change = np.divide(
        conditional_numbers - global_numbers,
        denominator,
        out=np.zeros_like(global_numbers),
        where=denominator > EPS
    )

    number_weights = np.exp(
        2.0
        * reliability
        * relative_change
    )

    if not np.all(
        np.isfinite(number_weights)
    ):

        raise RuntimeError(
            "Neispravne pojedinacne aritmeticke tezine."
        )

    if np.any(number_weights <= 0.0):

        raise RuntimeError(
            "Nepozitivna aritmeticka tezina."
        )

    return ArithmeticStatistics(
        single_angles=single_angles,
        pair_angles=pair_angles,
        number_weights=number_weights,
        effective_history=effective_history
    )


# ======================================================================
# QUANTUM PRIME INTERFERENCE
#
# Svaki kubit predstavlja jedan prost faktor.
#
# Qubit 0  -> 2
# Qubit 1  -> 3
# Qubit 2  -> 5
# ...
# Qubit 11 -> 37
#
# H:
# pocetna koherentna superpozicija.
#
# RZ:
# naucene uslovne faze pojedinacnih prostih faktora.
#
# RZZ:
# naucene medjusobne zavisnosti parova prostih faktora.
#
# RX:
# pretvaranje fazne strukture u izlazne amplitude.
#
# Pocetna superpozicija je deo kvantnog kola.
# Konacna prediktivna raspodela zavisi od naucene istorije.
# ======================================================================

def quantum_prime_distribution(
    statistics,
    phase_gain,
    verify=False
):

    circuit = QuantumCircuit(
        QUBITS
    )

    # --------------------------------------------------------------
    # Pocetna koherentna superpozicija.
    # --------------------------------------------------------------

    for qubit in range(QUBITS):

        circuit.h(
            qubit
        )

    # --------------------------------------------------------------
    # Pojedinacne uslovne faze.
    #
    # Negativan znak uskladjuje smer RZ rotacije
    # sa zavrsnom pozitivnom RX rotacijom.
    # --------------------------------------------------------------

    for qubit in range(QUBITS):

        angle = (
            -phase_gain
            * statistics.single_angles[qubit]
        )

        circuit.rz(
            float(angle),
            qubit
        )

    # --------------------------------------------------------------
    # Interakcije svih 66 parova prostih faktora.
    # --------------------------------------------------------------

    for index in range(
        len(PAIR_A)
    ):

        first = int(
            PAIR_A[index]
        )

        second = int(
            PAIR_B[index]
        )

        angle = (
            phase_gain
            * statistics.pair_angles[index]
        )

        circuit.rzz(
            float(angle),
            first,
            second
        )

    # --------------------------------------------------------------
    # Kvantno mesanje faza.
    # --------------------------------------------------------------

    for qubit in range(QUBITS):

        circuit.rx(
            np.pi / 2.0,
            qubit
        )

    # --------------------------------------------------------------
    # Qiskit lokalna simulacija.
    # --------------------------------------------------------------

    state = Statevector.from_instruction(
        circuit
    )

    amplitudes = state.data

    probabilities = (
        amplitudes.real ** 2
        + amplitudes.imag ** 2
    )

    norm = float(
        probabilities.sum()
    )

    if not np.isfinite(norm) or norm <= EPS:

        raise RuntimeError(
            "Nestala masa kvantnog aritmetickog stanja."
        )

    if not np.isclose(
        norm,
        1.0,
        atol=1.0e-10,
        rtol=0.0
    ):

        raise RuntimeError(
            "Qiskit stanje nije normalizovano."
        )

    probabilities /= norm

    if verify:

        if probabilities.shape != (
            MASK_SPACE,
        ):

            raise RuntimeError(
                "Pogresna dimenzija kvantnog stanja."
            )

        if np.any(probabilities < 0.0):

            raise RuntimeError(
                "Negativna kvantna verovatnoca."
            )

        if not np.all(
            np.isfinite(probabilities)
        ):

            raise RuntimeError(
                "Neispravna kvantna raspodela."
            )

    return probabilities


# ======================================================================
# KVANTNI ARITMETICKI FAKTOR
#
# q(M) je Qiskit verovatnoca aritmeticke maske M.
#
# F(M) = [1 + 4096 * q(M)]**quantum_power
#
# Faktor je pozitivan i omogucava da sve ostvarive
# kombinacije zadrze podrsku.
#
# Neostvarive maske nemaju nijednu sedmorku,
# pa ne doprinose normalizaciji.
# ======================================================================

def quantum_arithmetic_factors(
    probabilities,
    quantum_power
):

    factors = np.power(
        1.0
        + MASK_SPACE * probabilities,
        quantum_power
    )

    if not np.all(
        np.isfinite(factors)
    ):

        raise RuntimeError(
            "Neispravni kvantni aritmeticki faktori."
        )

    return factors


# ======================================================================
# ZAJEDNICKA RASPODELA SEDMORKE
#
# M(S) = aritmeticka maska sedmorke.
#
# w_i = naucena pojedinacna aritmeticka tezina.
#
# score(S) =
#
# F(M(S)) * suma_{i u S} w_i
#
# Normalizacija:
#
# Z =
#
# suma_M F(M) * suma_i I(M,i) * w_i
#
# I(M,i) je dobijeno Mobiusovom inverzijom.
#
# P(S) = score(S) / Z
#
# Mase maski se racunaju prema stvarnom broju
# i strukturi pripadajucih kombinacija.
#
# Retka maska ne dobija automatsku prednost
# samo zato sto ima malo kombinacija.
# ======================================================================

def structural_weight_sums(
    space,
    number_weights
):

    values = np.einsum(
        "ij,j->i",
        space.inclusion,
        number_weights,
        optimize=False
    )

    if np.any(values < 0.0):

        raise RuntimeError(
            "Negativna strukturna masa."
        )

    return values


def build_distribution(
    space,
    statistics,
    probabilities,
    quantum_power
):

    factors = quantum_arithmetic_factors(
        probabilities,
        quantum_power
    )

    weighted_counts = structural_weight_sums(
        space,
        statistics.number_weights
    )

    structural_scores = (
        factors
        * weighted_counts
    )

    partition = float(
        structural_scores.sum()
    )

    if not np.isfinite(partition) or partition <= 0.0:

        raise RuntimeError(
            "Neispravna normalizacija ABC raspodele."
        )

    structural_mass = (
        structural_scores / partition
    )

    if not np.isclose(
        structural_mass.sum(),
        1.0,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Strukturna raspodela nije normalizovana."
        )

    if np.any(
        structural_mass[~space.reachable]
        != 0.0
    ):

        raise RuntimeError(
            "Masa na neostvarivoj aritmetickoj maski."
        )

    return JointDistribution(
        quantum_probabilities=probabilities,
        quantum_factors=factors,
        number_weights=statistics.number_weights,
        structural_mass=structural_mass,
        partition=partition
    )


# ======================================================================
# VEROVATNOCA JEDNE SEDMORKE
# ======================================================================

def joint_probability(
    distribution,
    numbers,
    number_masks=NUMBER_MASKS
):

    indices = np.asarray(
        numbers,
        dtype=np.intp
    )

    if len(indices) != K:

        raise ValueError(
            "Potrebno je sedam brojeva."
        )

    if len(np.unique(indices)) != K:

        raise ValueError(
            "Sedmorka sadrzi duplikate."
        )

    mask = int(
        np.bitwise_or.reduce(
            number_masks[indices]
        )
    )

    individual_sum = float(
        distribution.number_weights[
            indices
        ].sum()
    )

    probability = (
        distribution.quantum_factors[mask]
        * individual_sum
        / distribution.partition
    )

    if not np.isfinite(probability):

        raise RuntimeError(
            "Neispravna verovatnoca sedmorke."
        )

    if probability < 0.0 or probability > 1.0 + 1.0e-10:

        raise RuntimeError(
            "Verovatnoca sedmorke van intervala."
        )

    return float(
        probability
    )


def combination_nll(
    distribution,
    numbers
):

    probability = joint_probability(
        distribution,
        numbers
    )

    if probability <= 0.0:

        return np.inf

    return -math.log(
        probability
    )


# ======================================================================
# UBRZANI NLL ZA VALIDACIJU
#
# Strukturni zbir pojedinacnih tezina ostaje isti
# za razlicite vrednosti quantum_power.
#
# Ne formiram ponovo celu raspodelu za svaki parametar.
# ======================================================================

def fast_nll(
    probabilities,
    quantum_power,
    weighted_counts,
    actual_mask,
    actual_weight
):

    factors = quantum_arithmetic_factors(
        probabilities,
        quantum_power
    )

    partition = float(
        np.dot(
            factors,
            weighted_counts
        )
    )

    score = (
        factors[actual_mask]
        * actual_weight
    )

    if partition <= 0.0 or score <= 0.0:

        return np.inf

    return float(
        math.log(partition)
        - math.log(score)
    )


# ======================================================================
# HRONOLOSKA VALIDACIJA
#
# Za predikciju kola t:
#
# Ulaz je kolo t-1.
#
# Dozvoljeni istorijski prelazi:
#
# 0 -> 1
# 1 -> 2
# ...
# t-2 -> t-1
#
# Rezultat kola t koristi se iskljucivo za merenje greske.
#
# U sledecoj iteraciji postaje deo poznate istorije.
# ======================================================================

def select_parameters(
    history,
    space,
    validation_start,
    validation_end
):

    losses = {

        parameters: 0.0

        for parameters in PARAMETER_GRID
    }

    prediction_count = 0

    for t in range(
        validation_start,
        validation_end
    ):

        distances = arithmetic_distances(
            history,
            t
        )

        actual_draw = history.draws[t]

        actual_mask = int(
            history.masks[t]
        )

        for bandwidth in BANDWIDTHS:

            statistics = conditional_statistics(
                history,
                t,
                distances,
                bandwidth
            )

            weighted_counts = structural_weight_sums(
                space,
                statistics.number_weights
            )

            actual_weight = float(
                statistics.number_weights[
                    actual_draw
                ].sum()
            )

            for phase_gain in PHASE_GAINS:

                probabilities = quantum_prime_distribution(
                    statistics,
                    phase_gain
                )

                for quantum_power in QUANTUM_POWERS:

                    parameters = Parameters(
                        bandwidth,
                        phase_gain,
                        quantum_power
                    )

                    losses[parameters] += fast_nll(
                        probabilities,
                        quantum_power,
                        weighted_counts,
                        actual_mask,
                        actual_weight
                    )

        prediction_count += 1

    if prediction_count == 0:

        raise RuntimeError(
            "Prazan validacioni skup."
        )

    mean_losses = {

        parameters: value / prediction_count

        for parameters, value in losses.items()
    }

    best_parameters = min(
        mean_losses,
        key=mean_losses.get
    )

    best_loss = float(
        mean_losses[best_parameters]
    )

    if not np.isfinite(best_loss):

        raise RuntimeError(
            "Nijedan validacioni model nema konacan NLL."
        )

    return best_parameters, best_loss


# ======================================================================
# PREDIKCIJA JEDNOG KOLA
# ======================================================================

def predict_distribution(
    history,
    space,
    target_index,
    parameters,
    verify=False
):

    distances = arithmetic_distances(
        history,
        target_index
    )

    statistics = conditional_statistics(
        history,
        target_index,
        distances,
        parameters.bandwidth
    )

    probabilities = quantum_prime_distribution(
        statistics,
        parameters.phase_gain,
        verify=verify
    )

    distribution = build_distribution(
        space,
        statistics,
        probabilities,
        parameters.quantum_power
    )

    return distribution, statistics


# ======================================================================
# NEZAVISNI TEST
#
# Parametri su zamrznuti nakon validacije.
#
# Koristim samo rezultate poznate pre ciljnog kola.
# ======================================================================

def evaluate_test(
    history,
    space,
    test_start,
    parameters
):

    total_loss = 0.0

    prediction_count = 0

    for t in range(
        test_start,
        history.size
    ):

        distribution, _ = predict_distribution(
            history,
            space,
            t,
            parameters
        )

        total_loss += combination_nll(
            distribution,
            history.draws[t]
        )

        prediction_count += 1

    if prediction_count == 0:

        raise RuntimeError(
            "Prazan test skup."
        )

    return total_loss / prediction_count


# ======================================================================
# PROVERA NEXT KOMBINACIJE
# ======================================================================

def valid_next_numbers(
    numbers,
    n=N
):

    values = tuple(
        sorted(
            int(value)
            for value in numbers
        )
    )

    if len(values) != K:

        return False

    if len(set(values)) != K:

        return False

    if min(values) < 0 or max(values) >= n:

        return False

    for index in range(
        K - MAX_CONSECUTIVE
    ):

        if (
            values[index + MAX_CONSECUTIVE]
            - values[index]
            == MAX_CONSECUTIVE
        ):

            return False

    return True


# ======================================================================
# EXACT ARITHMETIC MASK MAP
#
# Stanje dinamickog programiranja:
#
# DP[k, r, M]
#
# k = broj vec izabranih brojeva.
#
# r = duzina trenutnog uzastopnog niza.
#
# M = maska prostih faktora izabranih brojeva.
#
# DP sadrzi maksimalnu sumu individualnih tezina.
#
# Za svaki broj postoje tacno dve odluke:
#
# 1. Preskoci broj.
# 2. Izaberi broj.
#
# Izbor menja masku operacijom OR.
#
# Kada vise prethodnih maski dovede do iste nove maske,
# zadrzava se najbolji dozvoljeni rezultat.
#
# Za fiksnu zavrsnu masku Quantum faktor je konstantan,
# pa je dovoljno maksimizovati individualni zbir.
#
# Na kraju se primenjuje Quantum faktor svake maske.
#
# Ovaj postupak daje globalni maksimum dogovorene raspodele.
# ======================================================================

def exact_arithmetic_map(
    distribution,
    number_masks,
    bits,
    max_run=MAX_CONSECUTIVE
):

    n = len(number_masks)

    mask_count = 1 << bits

    if n < K:

        raise ValueError(
            "Nedovoljno brojeva za sedmorku."
        )

    if n > 63:

        raise ValueError(
            "Bit reprezentacija podrzava najvise 63 broja."
        )

    scores = np.full(
        (
            K + 1,
            max_run + 1,
            mask_count
        ),
        -np.inf,
        dtype=np.float64
    )

    paths = np.zeros(
        (
            K + 1,
            max_run + 1,
            mask_count
        ),
        dtype=np.uint64
    )

    scores[0, 0, 0] = 0.0

    all_masks = np.arange(
        mask_count,
        dtype=np.int32
    )

    mask_indices = np.arange(
        mask_count,
        dtype=np.intp
    )

    for number in range(n):

        weight = float(
            distribution.number_weights[number]
        )

        prime_mask = int(
            number_masks[number]
        )

        number_bit = np.uint64(
            1 << number
        )

        new_scores = np.full_like(
            scores,
            -np.inf
        )

        new_paths = np.zeros_like(
            paths
        )

        # ----------------------------------------------------------
        # ODLUKA 1
        #
        # Preskakanje trenutnog broja prekida uzastopni niz.
        # ----------------------------------------------------------

        best_runs = np.argmax(
            scores,
            axis=1
        )

        for selected in range(
            min(number, K) + 1
        ):

            runs = best_runs[selected]

            new_scores[
                selected,
                0,
                :
            ] = scores[
                selected,
                runs,
                mask_indices
            ]

            new_paths[
                selected,
                0,
                :
            ] = paths[
                selected,
                runs,
                mask_indices
            ]

        # ----------------------------------------------------------
        # ODLUKA 2
        #
        # Izbor trenutnog broja.
        # ----------------------------------------------------------

        next_masks = (
            all_masks | prime_mask
        )

        for selected in range(
            min(number, K - 1) + 1
        ):

            maximum_previous_run = min(
                selected,
                max_run - 1
            )

            for run in range(
                maximum_previous_run + 1
            ):

                old_scores = scores[
                    selected,
                    run
                ]

                active = np.flatnonzero(
                    np.isfinite(old_scores)
                )

                if active.size == 0:
                    continue

                destinations = next_masks[
                    active
                ]

                candidates = (
                    old_scores[active]
                    + weight
                )

                target_scores = new_scores[
                    selected + 1,
                    run + 1
                ]

                # Vise razlicitih starih maski moze dati
                # istu novu aritmeticku masku.

                np.maximum.at(
                    target_scores,
                    destinations,
                    candidates
                )

                winners = (
                    candidates
                    == target_scores[destinations]
                )

                winning_sources = active[
                    winners
                ]

                winning_destinations = destinations[
                    winners
                ]

                candidate_paths = (
                    paths[
                        selected,
                        run,
                        winning_sources
                    ]
                    | number_bit
                )

                target_paths = new_paths[
                    selected + 1,
                    run + 1
                ]

                # Kod potpuno jednakih skorova biramo
                # deterministicki jednu putanju.

                np.maximum.at(
                    target_paths,
                    winning_destinations,
                    candidate_paths
                )

        scores = new_scores
        paths = new_paths

    # --------------------------------------------------------------
    # Najbolji zbir po svakoj zavrsnoj maski.
    # --------------------------------------------------------------

    final_runs = np.argmax(
        scores[K],
        axis=0
    )

    best_by_mask = scores[
        K,
        final_runs,
        mask_indices
    ]

    paths_by_mask = paths[
        K,
        final_runs,
        mask_indices
    ]

    reachable = np.isfinite(
        best_by_mask
    )

    if not np.any(reachable):

        raise RuntimeError(
            "Nema dozvoljene zavrsne aritmeticke maske."
        )

    # --------------------------------------------------------------
    # Quantum faktor ulazi direktno u konacni izbor maksimuma.
    # --------------------------------------------------------------

    final_scores = np.full(
        mask_count,
        -np.inf,
        dtype=np.float64
    )

    final_scores[reachable] = (
        best_by_mask[reachable]
        * distribution.quantum_factors[reachable]
    )

    best_mask = int(
        np.argmax(final_scores)
    )

    best_score = float(
        final_scores[best_mask]
    )

    if not np.isfinite(best_score) or best_score <= 0.0:

        raise RuntimeError(
            "Neispravan zavrsni ABC maksimum."
        )

    selected_bits = int(
        paths_by_mask[best_mask]
    )

    best_combination = tuple(
        index
        for index in range(n)
        if selected_bits & (1 << index)
    )

    if len(best_combination) != K:

        raise RuntimeError(
            "MAP rekonstrukcija nema sedam brojeva."
        )

    if max_run == MAX_CONSECUTIVE:

        if not valid_next_numbers(
            best_combination,
            n=n
        ):

            raise RuntimeError(
                "MAP rekonstrukcija krsi NEXT pravila."
            )

    reconstructed_mask = int(
        np.bitwise_or.reduce(
            number_masks[
                np.asarray(
                    best_combination,
                    dtype=np.intp
                )
            ]
        )
    )

    if reconstructed_mask != best_mask:

        raise RuntimeError(
            "Pogresna rekonstrukcija aritmeticke maske."
        )

    best_probability = (
        best_score
        / distribution.partition
    )

    direct_probability = joint_probability(
        distribution,
        best_combination,
        number_masks=number_masks
    )

    if not np.isclose(
        direct_probability,
        best_probability,
        atol=1.0e-20,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Direktna i dinamicka MAP verovatnoca "
            "nisu saglasne."
        )

    return (
        best_combination,
        best_probability,
        best_mask
    )


# ======================================================================
# NEZAVISNA PROVERA MOBIUSOVE INVERZIJE
# ======================================================================

def verify_mobius():

    bits = 4

    size = 1 << bits

    original = np.arange(
        size,
        dtype=np.int64
    ) ** 2

    transformed = original.copy()

    for bit in range(bits):

        step = 1 << bit

        blocks = transformed.reshape(
            -1,
            2 * step
        )

        blocks[:, step:] += (
            blocks[:, :step]
        )

    reconstructed = mobius_inverse(
        transformed,
        bits
    )

    if not np.array_equal(
        reconstructed,
        original
    ):

        raise RuntimeError(
            "Mobiusova inverzija nije ispravna."
        )


# ======================================================================
# NEZAVISNA PROVERA QISKIT KOLA
#
# 1. Nulte faze daju jednaku masu baznih stanja.
#
# 2. Nenulta pojedinacna faza mora promeniti marginalnu
#    verovatnocu odgovarajuceg prostog faktora.
#
# 3. Nenulte interakcije moraju menjati izlaznu raspodelu
#    kada postoji odgovarajuca fazna struktura.
# ======================================================================

def verify_quantum_circuit():

    zero_statistics = ArithmeticStatistics(
        single_angles=np.zeros(
            QUBITS,
            dtype=np.float64
        ),
        pair_angles=np.zeros(
            len(PAIR_A),
            dtype=np.float64
        ),
        number_weights=np.ones(
            N,
            dtype=np.float64
        ),
        effective_history=1.0
    )

    zero_probabilities = quantum_prime_distribution(
        zero_statistics,
        1.0,
        verify=True
    )

    expected = (
        1.0 / MASK_SPACE
    )

    if not np.allclose(
        zero_probabilities,
        expected,
        atol=1.0e-12,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Neispravna kontrola nultih kvantnih faza."
        )

    single_angles = np.zeros(
        QUBITS,
        dtype=np.float64
    )

    single_angles[0] = 0.35
    single_angles[1] = -0.22

    single_statistics = ArithmeticStatistics(
        single_angles=single_angles,
        pair_angles=np.zeros(
            len(PAIR_A),
            dtype=np.float64
        ),
        number_weights=np.ones(
            N,
            dtype=np.float64
        ),
        effective_history=1.0
    )

    single_probabilities = quantum_prime_distribution(
        single_statistics,
        1.0,
        verify=True
    )

    first_marginal = float(
        single_probabilities[
            (ALL_MASKS & 1) != 0
        ].sum()
    )

    expected_marginal = (
        1.0 + math.sin(0.35)
    ) / 2.0

    if not np.isclose(
        first_marginal,
        expected_marginal,
        atol=1.0e-11,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Pogresan smer kvantne fazne modulacije."
        )

    pair_angles = np.zeros(
        len(PAIR_A),
        dtype=np.float64
    )

    pair_angles[0] = 0.70

    pair_statistics = ArithmeticStatistics(
        single_angles=single_angles,
        pair_angles=pair_angles,
        number_weights=np.ones(
            N,
            dtype=np.float64
        ),
        effective_history=1.0
    )

    pair_probabilities = quantum_prime_distribution(
        pair_statistics,
        1.0,
        verify=True
    )

    difference = float(
        np.max(
            np.abs(
                pair_probabilities
                - single_probabilities
            )
        )
    )

    if difference <= 1.0e-12:

        raise RuntimeError(
            "RZZ interakcija nije promenila raspodelu."
        )


# ======================================================================
# NEZAVISNA PROVERA KOMBINATORIKE I MAP DEKODERA
#
# Mali deterministicki prostor:
#
# brojevi 1-12
# prosti faktori 2, 3, 5, 7, 11
#
# Sve sedmorke proveravamo direktnom enumeracijom.
#
# Uporedjujem:
#
# - broj kombinacija po maski
# - zastupljenost pojedinacnih brojeva
# - ukupnu verovatnocu
# - globalni dozvoljeni MAP
# ======================================================================

def verify_exact_model():

    n = 12
    bits = 5

    masks = NUMBER_MASKS[
        :n
    ].copy()

    space = build_combination_space(
        masks,
        bits,
        K
    )

    mask_count = 1 << bits

    number_weights = np.exp(
        np.sin(
            np.arange(
                1,
                n + 1,
                dtype=np.float64
            ) * 0.73
        )
    )

    factors = (
        1.2
        + np.cos(
            np.arange(
                mask_count,
                dtype=np.float64
            ) * 0.41
        )
    )

    weighted_counts = (
        space.inclusion
        @ number_weights
    )

    structural_scores = (
        factors
        * weighted_counts
    )

    partition = float(
        structural_scores.sum()
    )

    distribution = JointDistribution(
        quantum_probabilities=(
            factors / factors.sum()
        ),
        quantum_factors=factors,
        number_weights=number_weights,
        structural_mass=(
            structural_scores / partition
        ),
        partition=partition
    )

    direct_multiplicity = np.zeros(
        mask_count,
        dtype=np.int64
    )

    direct_inclusion = np.zeros(
        (mask_count, n),
        dtype=np.int64
    )

    direct_mass = 0.0
    direct_maximum = -1.0

    for subset in combinations(
        range(n),
        K
    ):

        indices = np.asarray(
            subset,
            dtype=np.intp
        )

        mask = int(
            np.bitwise_or.reduce(
                masks[indices]
            )
        )

        direct_multiplicity[mask] += 1

        direct_inclusion[
            mask,
            indices
        ] += 1

        probability = joint_probability(
            distribution,
            subset,
            number_masks=masks
        )

        direct_mass += probability

        if valid_next_numbers(
            subset,
            n=n
        ):

            direct_maximum = max(
                direct_maximum,
                probability
            )

    if not np.array_equal(
        direct_multiplicity,
        space.multiplicity
    ):

        raise RuntimeError(
            "Neispravna visestrukost aritmetickih maski."
        )

    if not np.array_equal(
        direct_inclusion,
        space.inclusion
    ):

        raise RuntimeError(
            "Neispravna zastupljenost brojeva po maskama."
        )

    if not np.isclose(
        direct_mass,
        1.0,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Kontrolna ABC raspodela nije normalizovana."
        )

    (
        _,
        optimized_probability,
        _
    ) = exact_arithmetic_map(
        distribution,
        masks,
        bits
    )

    if not np.isclose(
        optimized_probability,
        direct_maximum,
        atol=1.0e-13,
        rtol=1.0e-11
    ):

        raise RuntimeError(
            "Dinamicki MAP nije saglasan "
            "sa potpunom enumeracijom."
        )


# ======================================================================
# FORMATIRANJE
# ======================================================================

def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


# ======================================================================
# JEDAN NEZAVISAN MODEL ZA JEDAN CSV
# ======================================================================

def run_model(
    path,
    space
):

    draws = load_csv(
        path
    )

    history = ArithmeticHistory(
        draws
    )

    n = history.size

    validation_start = int(
        n * TRAIN_RATIO
    )

    test_start = int(
        n * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        2 <= validation_start
        < test_start
        < n
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    # --------------------------------------------------------------
    # VALIDACIJA
    # --------------------------------------------------------------

    parameters, validation_loss = select_parameters(
        history,
        space,
        validation_start,
        test_start
    )

    # --------------------------------------------------------------
    # TEST
    # --------------------------------------------------------------

    test_loss = evaluate_test(
        history,
        space,
        test_start,
        parameters
    )

    # --------------------------------------------------------------
    # ZAVRSNO UCENJE NA CELOJ ISTORIJI
    #
    # target_index = n
    #
    # Poznati su svi prelazi:
    #
    # 0 -> 1
    # ...
    # n-2 -> n-1
    #
    # Ulaz za NEXT je poslednje poznato kolo n-1.
    # --------------------------------------------------------------

    distribution, statistics = predict_distribution(
        history,
        space,
        n,
        parameters,
        verify=True
    )

    # --------------------------------------------------------------
    # PROVERA KVANTNE DEGENERACIJE
    # --------------------------------------------------------------

    active_quantum = (
        distribution.quantum_probabilities[
            space.reachable
        ]
    )

    quantum_spread = float(
        np.ptp(
            active_quantum
        )
    )

    individual_spread = float(
        np.ptp(
            distribution.number_weights
        )
    )

    if (
        quantum_spread <= 1.0e-15
        and individual_spread <= 1.0e-14
    ):

        raise RuntimeError(
            "Degenerisana aritmeticka raspodela."
        )

    # --------------------------------------------------------------
    # EXACT ARITHMETIC MAP
    # --------------------------------------------------------------

    (
        best_combination,
        best_probability,
        best_mask
    ) = exact_arithmetic_map(
        distribution,
        NUMBER_MASKS,
        QUBITS
    )

    if not space.reachable[best_mask]:

        raise RuntimeError(
            "Izabrana je neostvariva aritmeticka maska."
        )

    next_numbers = tuple(
        int(number) + 1
        for number in best_combination
    )

    # --------------------------------------------------------------
    # PROVERA RADIKALA PROIZVODA SEDMORKE
    # --------------------------------------------------------------

    product = math.prod(
        next_numbers
    )

    expected_radical = radical_from_mask(
        best_mask
    )

    direct_radical = 1

    for prime_value in PRIMES:

        prime = int(
            prime_value
        )

        if product % prime == 0:

            direct_radical *= prime

    if direct_radical != expected_radical:

        raise RuntimeError(
            "Radikal NEXT kombinacije nije ispravan."
        )

    # --------------------------------------------------------------
    # KRATAK ISPIS
    # --------------------------------------------------------------

    print(path.name)

    print(
        f"VALIDACIJA | NLL {validation_loss:.8f}"
    )

    print(
        f"TEST       | NLL {test_loss:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(next_numbers)}"
    )

    # --------------------------------------------------------------
    # OPCIONA DIJAGNOSTIKA
    # --------------------------------------------------------------

    if DETAILS:

        print(
            f"KOLA       | {n}"
        )

        print(
            f"PRELAZI    | {n - 1}"
        )

        print(
            f"BANDWIDTH  | {parameters.bandwidth:.6f}"
        )

        print(
            f"FAZA       | {parameters.phase_gain:.6f}"
        )

        print(
            f"Q POWER    | {parameters.quantum_power:.6f}"
        )

        print(
            f"EFEKTIVNA  | {statistics.effective_history:.4f}"
        )

        print(
            f"MASKA      | {best_mask:012b}"
        )

        print(
            f"RADIKAL    | {expected_radical}"
        )

        print(
            f"PROIZVOD   | {product}"
        )

        print(
            f"MASK COUNT | {int(space.multiplicity[best_mask])}"
        )

        print(
            f"Q RASPON   | {quantum_spread:.12e}"
        )

        print(
            f"PARTITION  | {distribution.partition:.12e}"
        )

        print(
            f"MASA       | "
            f"{distribution.structural_mass.sum():.12f}"
        )

        print(
            f"P(NEXT)    | {best_probability:.14e}"
        )

        print(
            f"KOMBINACIJE| {TOTAL_COMBINATIONS}"
        )

        # Maksimum bez ogranicenja uzastopnih brojeva.

        (
            unrestricted,
            unrestricted_probability,
            _
        ) = exact_arithmetic_map(
            distribution,
            NUMBER_MASKS,
            QUBITS,
            max_run=K
        )

        if unrestricted_probability + 1.0e-20 < best_probability:

            raise RuntimeError(
                "Neispravan odnos ogranicenog "
                "i neogranicenog maksimuma."
            )

        if unrestricted != best_combination:

            raw_numbers = tuple(
                int(value) + 1
                for value in unrestricted
            )

            print(
                f"RAW MAP    | {format_numbers(raw_numbers)}"
            )

            print(
                f"RAW P      | {unrestricted_probability:.14e}"
            )

    print()

    return ModelResult(
        path=path,
        draws=draws,
        parameters=parameters,
        validation=validation_loss,
        test=test_loss,
        next_numbers=next_numbers,
        next_probability=best_probability,
        quantum_probabilities=(
            distribution.quantum_probabilities.copy()
        ),
        number_weights=(
            distribution.number_weights.copy()
        ),
        structural_mass=(
            distribution.structural_mass.copy()
        ),
        arithmetic_mask=best_mask
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
#
# Proveravam:
#
# - istorijske ulaze
# - Qiskit raspodele
# - naucene individualne aritmeticke tezine
# - zajednicke mase aritmetickih struktura
#
# Jednake NEXT kombinacije ne menjam proizvoljno.
# ======================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.draws,
            second.draws
        )

        same_quantum = np.allclose(
            first.quantum_probabilities,
            second.quantum_probabilities,
            atol=1.0e-14,
            rtol=1.0e-10
        )

        same_individual = np.allclose(
            first.number_weights,
            second.number_weights,
            atol=1.0e-12,
            rtol=1.0e-10
        )

        same_structural = np.allclose(
            first.structural_mass,
            second.structural_mass,
            atol=1.0e-14,
            rtol=1.0e-10
        )

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(first.path.name)
        print(second.path.name)

        if same_history:

            print(
                "Ulazne istorije su identicne."
            )

        elif (
            same_quantum
            and same_individual
            and same_structural
        ):

            print(
                "UPOZORENJE | Razlicite istorije daju "
                "istu ABC raspodelu."
            )

        elif same_quantum:

            print(
                "Ista kvantna raspodela uz razlicite "
                "pojedinacne aritmeticke tezine."
            )

        else:

            print(
                "Razlicite aritmeticke raspodele imaju "
                "isti dozvoljeni MAP maksimum."
            )

        if DETAILS:

            quantum_distance = 0.5 * float(
                np.abs(
                    first.quantum_probabilities
                    - second.quantum_probabilities
                ).sum()
            )

            structural_distance = 0.5 * float(
                np.abs(
                    first.structural_mass
                    - second.structural_mass
                ).sum()
            )

            number_distance = float(
                np.linalg.norm(
                    first.number_weights
                    - second.number_weights
                )
            )

            print(
                f"TV QUANTUM | {quantum_distance:.12f}"
            )

            print(
                f"TV MASKS   | {structural_distance:.12f}"
            )

            print(
                f"BROJEVI    | {number_distance:.12f}"
            )

            print(
                f"P1         | {first.next_probability:.14e}"
            )

            print(
                f"P2         | {second.next_probability:.14e}"
            )

        print()


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 66)
    print("Quantum ABC Conjecture V1")
    print("Prime Radicals | Quantum Multiplicative Interference")
    print("Qiskit 12 Qubits | Mobius Inversion | Exact Mask MAP")
    print("=" * 66)
    print()

    # --------------------------------------------------------------
    # Deterministicke interne matematicke provere.
    # --------------------------------------------------------------

    verify_mobius()

    verify_quantum_circuit()

    verify_exact_model()

    # --------------------------------------------------------------
    # Kombinatorni prostor je zajednicki za Loto 7/39.
    #
    # Ne sadrzi istorijske rezultate.
    #
    # Svaki CSV dobija zasebno naucen model.
    # --------------------------------------------------------------

    space = build_combination_space(
        NUMBER_MASKS,
        QUBITS,
        K
    )

    if int(
        space.multiplicity.sum()
    ) != TOTAL_COMBINATIONS:

        raise RuntimeError(
            "Nepotpuna kombinatorika Loto 7/39."
        )

    if DETAILS:

        print(
            f"PROSTI BROJEVI   | {QUBITS}"
        )

        print(
            f"KVANTNA STANJA   | {MASK_SPACE}"
        )

        print(
            f"OSTVARIVE MASKE  | "
            f"{int(space.reachable.sum())}"
        )

        print(
            f"UKUPNO SEDMORKI  | {TOTAL_COMBINATIONS}"
        )

        print()

    results = []

    for path in FILES:

        result = run_model(
            path,
            space
        )

        results.append(result)

    check_duplicate_results(
        results
    )

    print("=" * 66)


# ======================================================================
# POKRETANJE
# ======================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum ABC Conjecture V1
Prime Radicals | Quantum Multiplicative Interference
Qiskit 12 Qubits | Mobius Inversion | Exact Mask MAP
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.54861149
TEST       | NLL 16.54875315
NEXT       | 07 23 24 25 31 33 39

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.54600960
TEST       | NLL 16.55548027
NEXT       | 01 02 19 25 28 34 37

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.54141043
TEST       | NLL 16.54161184
NEXT       | 06 07 12 13 29 31 34

==================================================================
"""



"""
ABC conjecture i matematički pojam radikala broja — proizvoda njegovih različitih prostih faktora.

- Brojeve predstavljam preko 12 prostih faktora dostupnih u intervalu 1-39.
- Učim istorijske prelaze između aritmetičkih struktura sedmorki.
- Qiskit koristi 12 kubita i 4.096 baznih stanja za interferenciju aritmetičkih struktura.
- NEXT određujem iz zajedničke raspodele kombinacija uz korekciju broja kombinacija koje dele istu strukturu.
Nova ideja je učenje multiplikativnih zavisnosti između brojeva.

Model razlikuje sedmorke koje imaju iste proste faktore, bez proizvoljnog izbora prve kombinacije.

- Aritmetička struktura: 12 prostih brojeva od 2 do 37, radikali i eksponenti prostih faktora.
- Quantum: 12 kubita, 4.096 baznih stanja, RZ, RZZ i RX operacije.
- Učenje: uslovne multiplikativne zavisnosti između uzastopnih kola.
- Normalizacija: Möbiusova inverzija nad skupovima prostih faktora.
- NEXT: egzaktno dinamičko programiranje nad aritmetičkim maskama.
- Validacija i test: NLL cele sedmorke.
Model koristi matematičku ideju radikala iz ABC hipoteze. Qiskit amplitude neposredno određuju prediktivnu raspodelu.


Posebnost V1: kvantni model uči zavisnosti između prostih faktora, a Möbiusova inverzija omogućava normalizaciju svih 15.380.937 sedmorki bez njihove pojedinačne enumeracije tokom treninga.

Klasični deo računa aritmetičke statistike, normalizaciju i egzaktni MAP. Qiskit simulacija učestvuje u validaciji, testu i NEXT predikciji.

Matematički sam pregledao konstrukciju. Ugrađene provere pokreću se zajedno sa programom.
"""
