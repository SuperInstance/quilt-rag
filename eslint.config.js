// Flat config, for ESLint 10.
//
// The old .eslintrc.cjs could not be used any more: ESLint 9 made
// eslint.config.* the default and ESLint 10 removed the eslintrc path.
// This is the same rule set, expressed the flat way:
//
//   eslint:recommended                    -> js.configs.recommended
//   plugin:@typescript-eslint/recommended -> the eslint-recommended base
//                                           overrides plus the plugin's
//                                           own rules
//   env: node, es2022                     -> globals.node, ecmaVersion 2022
//   ignorePatterns: dist, node_modules   -> the first ignores block
//
// The typescript base rules are still on for TypeScript files, exactly as
// the plugin's eslint-recommended set has always done.
import js from '@eslint/js'
import tsParser from '@typescript-eslint/parser'
import tsPlugin from '@typescript-eslint/eslint-plugin'
import globals from 'globals'

const tsBase = tsPlugin.configs['eslint-recommended'].overrides[0].rules

export default [
  {
    ignores: ['dist/**', 'node_modules/**'],
  },
  {
    ...js.configs.recommended,
    files: ['**/*.js', '**/*.ts'],
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: 'module',
      globals: { ...globals.node },
    },
  },
  {
    files: ['**/*.ts'],
    languageOptions: {
      parser: tsParser,
    },
    plugins: {
      '@typescript-eslint': tsPlugin,
    },
    rules: {
      ...tsBase,
      ...tsPlugin.configs.recommended.rules,
    },
  },
]
