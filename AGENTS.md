# Repository Guidelines

## Project Structure & Module Organization

D2J was created to port the examples in [smolix/d2l-neu](https://github.com/smolix/d2l-neu) to Kotlin. Consult the upstream repository as needed for the original implementations and explanations.

Consult the notebooks in [takanori-ugai/d2l-kotlin](https://github.com/takanori-ugai/d2l-kotlin) as needed for examples of how to use D2J.

D2J implements examples from *Dive into Deep Learning* in Kotlin using Deep Java Library (DJL). Models, training examples, and runnable entry points live in `src/main/kotlin/jp/live/ugai/d2j/`. Shared helpers live in its `util/` package. Java sources are under `src/main/java/`. Tests mirror the source packages under `src/test/kotlin/`, and fixtures such as `action_discus_throw.png` live in `src/test/resources/`.

## Build, Test, and Development Commands

Use the Gradle wrapper with JDK 17 or newer. The build targets JVM 17, and CI runs on JDK 17, 21, and 25.

- `./gradlew build -x detekt` matches CI and compiles, tests, and packages the project.
- `./gradlew run` runs the default batch normalization example.
- `./gradlew execute -PmainClass=jp.live.ugai.d2j.TransformerKt` runs the Transformer example using its top-level Kotlin entry point.
- `./gradlew ktlintCheck spotlessCheck` checks Kotlin style and Java formatting. Use `ktlintFormat` or `spotlessApply` to apply fixes. Run `./gradlew detekt` separately for static analysis with `config/detekt.yml`.

## Coding Style & Naming Conventions

Use four-space indentation in Kotlin, PascalCase for classes, and lowerCamelCase for functions. Follow established mathematical variable names where they make model code easier to compare with the book. The repository disables ktlint's property-naming rule. Java uses Google Java Format through Spotless.

After changing Kotlin code, run `./gradlew ktlintFormat` to keep the formatting consistent.

## Testing Guidelines

Use JUnit Jupiter and name test classes `*Test`. Prefer descriptive test methods such as `decodingIsCausalAndMatchesCachedChunks`. Use small CPU tensors for model regression tests when practical. Run the suite with `./gradlew test` or target a class with `./gradlew test --tests '*TransformerTest'`. The test task generates a JaCoCo XML report that CI uploads to Codecov. The build defines no minimum coverage threshold.

## Commit & Pull Request Guidelines

Use short, imperative commit subjects that name the change, such as “Fix positional encoding shape and dtype handling.” Automated dependency updates use `build(deps):`. In pull requests, summarize the affected examples, link any related issue, and list the tests or example commands you ran. Include before-and-after output when a change affects a plot or model result.
